"""Closed-world admission and raw-output binding controls; CPU-only evidence."""
import importlib
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'experiments/t8r_speed/paired_k32_qualification.py'
sys.path.insert(0, str(PATH.parent))
spec=importlib.util.spec_from_file_location('paired_k32_qualification',PATH)
q=importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def options():
    return SimpleNamespace(paired_k32_numerics=True,artifact=q.REPLAY_ARTIFACT,groups=q.GROUP,
        ms='1,512,2048',no_graph=True,ncu=False,power_s=0,warmup=0,iters=0,
        input_manifest='immutable-inputs.json',routing=None,single_routing_file=None,
        profile_native_file='/held/native.so',paired_k32_source_sha256='a'*64)


def test_exact_scope_admits():
    q.require_options(options(),stubbed=False)


def test_fixed_timing_scope_requires_exact_event_and_power_counts():
    args=options();args.paired_k32_timing=True;args.warmup=10;args.iters=30;args.power_s=3.0
    q.require_options(args,stubbed=False)
    args.iters=31
    with pytest.raises(ValueError):q.require_options(args,stubbed=False)


@pytest.mark.parametrize('key,value',[
    ('artifact','/arbitrary/model'),('groups','experts.R1024.L11'),('ms','1,2048'),
    ('no_graph',False),('ncu',True),('power_s',30),('warmup',1),('iters',1),
    ('input_manifest',None),('routing','/new/routes'),('single_routing_file','/history'),
    ('profile_native_file',None),('paired_k32_source_sha256',None),
    ('paired_k32_source_sha256','z'*64),
])
def test_closed_scope_refuses_overrides(key,value):
    args=options();setattr(args,key,value)
    with pytest.raises(ValueError,match='exact A8SE'):
        q.require_options(args,stubbed=False)


def test_stubbed_vllm_refuses():
    with pytest.raises(ValueError,match='stubbed vLLM'):
        q.require_options(options(),stubbed=True)


def report(tmp_path,build):
    from experiments.t8r_speed.declared_inputs import DeclaredInputs
    from declared_inputs_support import manifest_value, write_manifest
    # Both arms hold the same real input inode and declaration.
    tmp_path.mkdir(parents=True, exist_ok=True)
    owned = tmp_path.parent / 'owned-input'
    if not owned.exists():
        owned.write_bytes(b'owned input')
    declaration = tmp_path.parent / 'declared.json'
    entry = {'path': str(owned), 'offset': 0, 'bytes': owned.stat().st_size,
             'sha256': hashlib.sha256(owned.read_bytes()).hexdigest()}
    write_manifest(declaration, manifest_value([entry], 'whole'))
    reader = DeclaredInputs(declaration)
    reader.read(owned)
    reader.close()
    cells={}
    for key in ('1','512','2048'):
        outputs={}
        for role in ('gate_up','down_routes','out'):
            path=tmp_path/(key+'-'+role)
            path.parent.mkdir(parents=True,exist_ok=True)
            raw=b'actual raw words'+key.encode()+role.encode()
            path.write_bytes(raw)
            outputs[role]={'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
                'bytes':len(raw),'shape':[1,len(raw)//2],'dtype':'torch.bfloat16'}
        cells[key]={'outputs':outputs,'input_hashes':{'x':'owned'},'native_paired_build':build,
            'repeat_bits_equal':True,'independent_token_sum_equal':True,
            'independent_reference':{'bounded_numeric_pass':True},
            'geometry':{mode:{'paired':bool(build and key!='1'),'bm':128} for mode in ('0','2')}}
    synthetic={}
    for K in ('128','192'):
        control=copy.deepcopy(cells['512']);control['diagnostic_grid']=1
        control['geometry']={mode:{'paired':bool(build and (mode=='0' or K=='192')),'bm':128} for mode in ('0','2')}
        synthetic[K]=control
    return {'meta':{'paired_k32':{'input_manifest_sha256':reader.manifest_sha256},
        'direct_input_bindings':reader.direct_record,
        'native_code_artifact':{k:'d'*64 for k in ['before_load_sha256','after_load_sha256','after_profile_sha256']}},
        'results':[{'ok':True,'cells':cells,'synthetic_controls':synthetic}]}


def test_comparator_reads_exact_words(tmp_path):
    a=report(tmp_path/'baseline',False);b=report(tmp_path/'candidate',True)
    result=q.compare_reports(a,b)
    assert result['exact_words_equal'] and len(result['compared'])==9


@pytest.mark.parametrize('fault', ['source','native','population','input','output','bytes','build','reference','dispatch','ownership','ownership_between_arms'])
def test_comparator_refuses_unqualified_or_changed_evidence(tmp_path,fault):
    a=report(tmp_path/'baseline',False);b=report(tmp_path/'candidate',True)
    cell=b['results'][0]['cells']['512']
    if fault=='source':b['meta']['paired_k32']['input_manifest_sha256']='e'*64
    elif fault=='native':b['meta']['native_code_artifact']['after_profile_sha256']='e'*64
    elif fault=='population':b['results'][0]['cells'].pop('1')
    elif fault=='input':cell['input_hashes']['x']='unowned'
    elif fault=='output':cell['outputs']['gate_up']['sha256']='e'*64
    elif fault=='bytes':Path(cell['outputs']['gate_up']['path']).write_bytes(b'changed after report')
    elif fault=='build':cell['native_paired_build']=False
    elif fault=='reference':cell['independent_reference']['bounded_numeric_pass']=False
    elif fault=='dispatch':cell['geometry']['0']['paired']=False
    elif fault=='ownership':b['meta']['direct_input_bindings']['after']={'changed':'fingerprint'}
    else:b['meta']['direct_input_bindings'].update(before={'other':'fingerprint'},after={'other':'fingerprint'})
    with pytest.raises(ValueError):q.compare_reports(a,b)


def test_driver_admits_only_new_numeric_mode(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(PATH.parent))
    gate = importlib.import_module("bench_t8r").require_single_replay_options
    args = options()
    gate(args, stubbed=False)
    args.paired_k32_numerics = False
    with pytest.raises(ValueError):
        gate(args, stubbed=False)


def _cpu_native(monkeypatch, module=None):
    from tessera import routed_fused as rf
    from routed_window_classes_support import allow_cpu, projection
    allow_cpu(monkeypatch)
    if module is not None:
        monkeypatch.setattr(rf, '_ext', lambda library: module)
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3")
    return rf.FusedRoutedWindowMoE.from_bundles(
        *[projection((4, 4, 4, 4), family="e4m3") for _ in range(3)],
        expert_classes=[{"start": 0, "end": 4, "q256": {"w13": [1024, 1024], "w2": [1024]}}])


def _cpu_numeric_owner(monkeypatch):
    torch = pytest.importorskip("torch")
    from tessera import routed_fused as rf
    def launch(mode, *args):
        args[-3].fill_(mode + 1)
    def token_sum(routed, out, top_k):
        routes = routed.reshape(out.shape[0], top_k, out.shape[1]).float()
        total = torch.zeros_like(routes[:, 0])
        for route in range(top_k):
            total.add_(routes[:, route])
        out.copy_(total.bfloat16())
    lib = SimpleNamespace(PAIRED_K32_BUILD=False, paired_k32_scope=lambda *args: False,
        launch_smem_bytes=lambda *args: 40976, max_dynamic_smem_bytes=lambda index: 101376,
        routed_fused_forward=launch, token_sum=token_sum)
    native = _cpu_native(monkeypatch, lib)
    monkeypatch.setattr(rf, 'quantized_routed_input',
        lambda x, scale, rows, family, device: (x, torch.ones(rows, device=device)))
    monkeypatch.setattr(rf, '_sm_count', lambda device: 1)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    return native, lib


@pytest.mark.parametrize('fault', [None, 'repeat', 'missing_role', 'reduction', 'profile', 'foreign'])
def test_production_uniform_numeric_observer_and_refusals(tmp_path, monkeypatch, fault):
    torch = pytest.importorskip("torch")
    native, lib = _cpu_numeric_owner(monkeypatch)
    foreign = _cpu_native(monkeypatch, lib)
    if fault == 'missing_role':
        def without_down(kernel, x, ids, weights, **kwargs):
            routing = kernel.routing(ids, weights)
            act = torch.empty((routing.routes, native.down.cols), dtype=torch.bfloat16)
            kernel.launch(0, x, None, routing, a_row_mode=0, mul_weight=False, limit=float('inf'), out=act)
            return torch.full((x.shape[0], native.down.rows), 6, dtype=torch.bfloat16)
        monkeypatch.setattr(type(native.uniform), 'forward', without_down)
    calls = 0
    def call(x, ids, weights):
        nonlocal calls
        calls += 1
        if fault == 'foreign':
            foreign(x, ids, weights)
        out = native(x, ids, weights)
        if fault == 'repeat' and calls == 2:
            out[0, 0] += 1
        if fault == 'reduction':
            out[0, 0] += 1
        return out
    call.native_adapter = native
    def profile(fn, **kwargs):
        return {'top': {f'routed_fused_kernel<true, {mode}, false, false, 4, false, 64, false, false>':
            {'count_per_call': 2 if fault == 'profile' else 1} for mode in (0, 2)}}
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    weights = torch.ones(2, 2)
    args = (call, None, x, ids, weights, tmp_path / 'words')
    errors = {'repeat': 'repeated forward bits differ',
              'missing_role': 'numeric forward did not expose both native roles',
              'reduction': 'native reduction differs from independent fixed-order FP32 sum',
              'profile': 'actual profiled native role differs from paired dispatch scope'}
    if fault in (None, 'foreign'):
        result = q.numeric_cell(*args, kernel_profile=profile, independent_reference=False)
        assert result['repeat_bits_equal'] and result['independent_token_sum_equal']
        assert (tmp_path / 'words' / 'out.bin').read_bytes() == q._words(native(x, ids, weights))
    else:
        with pytest.raises(ValueError, match=errors[fault]):
            q.numeric_cell(*args, kernel_profile=profile, independent_reference=False)
    # A later production call must not see the diagnostic observer after any exit.
    assert torch.equal(native(x, ids, weights), torch.full((2, 128), 6, dtype=torch.bfloat16))


@pytest.mark.parametrize('fault',[None,'output','stored'])
def test_timing_guards_accepted_words_before_unprofiled_events(tmp_path,monkeypatch,fault):
    torch = pytest.importorskip("torch")
    from tessera import routed_fused as rf
    native = _cpu_native(monkeypatch)
    original=torch.ones((1,native.down.rows),dtype=torch.bfloat16,device='cpu')
    raw=q._words(original);digest=hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(q,'NUMERIC_RECEIPT',str(tmp_path/'RESULT.json'))
    stored=tmp_path/'baseline/numeric-words/1/out.bin';stored.parent.mkdir(parents=True)
    stored.write_bytes(raw if fault!='stored' else b'changed')
    def fn(*args):return original+1 if fault=='output' else original
    fn.native_adapter=native
    lib=SimpleNamespace(PAIRED_K32_BUILD=False,paired_k32_scope=lambda *a:False,
        launch_smem_bytes=lambda *a:40976,max_dynamic_smem_bytes=lambda *a:101376)
    monkeypatch.setattr(rf,'_ext',lambda *a:lib)
    phases=[]
    def events(call,warm,iters):
        phases.append('events');return [1.0]*iters
    def profile(call,**kwargs):
        phases.append('profile')
        return {'top':{f'routed_fused_kernel<true, {m}, false, false, 4, false, 64, false, false>':
                       {'count_per_call':1} for m in (0,2)}}
    def sample(call,seconds,**kwargs):
        phases.append('power')
        return {'calls_per_j':123,'source':'control','power_series_unix_w':[]}
    args=(fn,torch.ones(1,128,device='cpu'),torch.zeros(1,2,dtype=torch.int32,device='cpu'),torch.ones(1,2,device='cpu'))
    kwargs=dict(certificate={'compared':[{'M':1,'role':'out','bytes':len(raw),'sha256':digest}]},
                time_events=events,summarize=lambda x:{'median_ms':1},kernel_profile=profile,
                power=SimpleNamespace(sample_during=sample))
    if fault:
        with pytest.raises(ValueError,match='stored numeric words'):q.timing_cell(*args,**kwargs)
        assert phases==[]
    else:
        result=q.timing_cell(*args,**kwargs)
        assert phases==['events','profile','power'] and len(result['raw_events_ms'])==30
        assert result['power']['calls_per_j'] is None
