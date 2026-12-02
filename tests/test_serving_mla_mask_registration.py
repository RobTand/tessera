"""Runtime-scoped causal plugin registration test; pinned stock vLLM required."""
import importlib
import pytest
# Match the runtime consumer's optional boundary before importing Tessera.
# Do not hide unrelated failures inside an installed prerequisite.
for dependency in (
    'vllm.v1.attention.backends.registry',
    'vllm.v1.attention.backends.mla.flashinfer_mla_sparse',
    'vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120',
    'vllm.v1.attention.backends.mla.index_group',
):
    try:
        importlib.import_module(dependency)
    except ModuleNotFoundError as exc:
        # An absent parent also means the requested prerequisite is unavailable.
        if exc.name == dependency or (
            exc.name and dependency.startswith(exc.name + '.')
        ):
            pytest.skip(f'requires optional MLA prerequisite {dependency}: {exc}',
                        allow_module_level=True)
        raise
from tessera.serving import flags, register
from vllm.v1.attention.backends.registry import AttentionBackendEnum

@pytest.fixture
def registration_flags(monkeypatch):
    """Isolate both flags read by register(), including its default-off arm."""
    names = ('TESSERA_RESEARCH_GLM53_NOPE', 'TESSERA_RESEARCH_MLA_MASK_SKIP')
    for name in names:
        flags.reset_for_tests(name)
        monkeypatch.delenv(name, raising=False)
    try:
        yield
    finally:
        for name in names:
            flags.reset_for_tests(name)


def test_explicit_mask_skip_flag_registers_stock_enum(monkeypatch, registration_flags):
    backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120
    previous=backend.get_path() if backend.is_overridden() else None
    try:
        backend.clear_override();flags.reset_for_tests('TESSERA_RESEARCH_MLA_MASK_SKIP')
        monkeypatch.delenv('TESSERA_RESEARCH_GLM53_NOPE',raising=False)
        monkeypatch.setenv('TESSERA_RESEARCH_MLA_MASK_SKIP','1')
        register()
        assert backend.is_overridden(), 'explicit mask-skip flag did not register stock enum'
        assert backend.get_path()=='tessera.serving.mla_sparse_sm120.TesseraMLASparseSM120Backend'
    finally:
        backend.clear_override();flags.reset_for_tests('TESSERA_RESEARCH_MLA_MASK_SKIP')
        if previous:
            from vllm.v1.attention.backends.registry import register_backend
            register_backend(backend,previous)

@pytest.fixture
def impl(monkeypatch):
    from tessera.serving import mla_sparse_sm120 as module
    module.flags.reset_for_tests(module.FLAG)
    monkeypatch.setenv(module.FLAG,'1')
    monkeypatch.setattr(module,'qualified_source_refusal',lambda:None)
    monkeypatch.setattr(module.telemetry,'emit_route',lambda *a,**k:None)
    instance=object.__new__(module.TesseraMLASparseSM120Impl)
    instance._tessera_mla_context=(True,object())
    instance.num_heads=32;instance.kv_lora_rank=512;instance.qk_nope_head_dim=256
    instance.qk_rope_head_dim=0;instance.kv_scale_format='arbitrary_fp32';instance.scale=1/16
    yield module,instance
    module.flags.reset_for_tests(module.FLAG)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('operand,view', [
    ('q', 'shifted'), ('kv', 'shifted'),
    ('q', 'negative'), ('kv', 'negative'), ('indices', 'negative'),
])
def test_raw_tensor_view_uses_stock(impl, monkeypatch, device, operand, view):
    from unittest.mock import Mock
    import torch

    module, instance = impl
    if device == 'cpu':
        monkeypatch.setattr(torch.Tensor, 'is_cuda', True)
        monkeypatch.setattr(module, '_capturing', lambda _: False)
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (12, 1))
    elif not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip('requires actual SM121 CUDA runtime')

    inputs = dict(q=torch.empty(66, 32, 512, device=device, dtype=torch.bfloat16)[:65],
                  kv=torch.empty(2, 64, 656, device=device, dtype=torch.uint8)[:1],
                  indices=torch.empty(65, 2176, device=device, dtype=torch.int32))
    assert instance._refusal(*inputs.values()) is None
    base = inputs[operand]
    if view == 'shifted':
        changed = base.as_strided(base.shape, base.stride(), storage_offset=1)
        assert changed.data_ptr() % 16 == base.element_size()
        reason = 'unqualified tensor geometry, dtype, device or alignment'
    else:
        changed = torch._neg_view(base)
        assert changed.is_neg() and changed.data_ptr() == base.data_ptr()
        reason = 'lazy-negative tensor view'
    assert changed.is_contiguous()
    inputs[operand] = changed
    refusal = instance._refusal(*inputs.values())
    assert refusal == reason

    stock = Mock(return_value=object())
    monkeypatch.setattr(module.FlashInferMLASparseSM120Impl, '_run_mqa_kernel', stock)
    assert instance._run_mqa_kernel(*inputs.values()) is stock.return_value
    stock.assert_called_once_with(*inputs.values())


@pytest.mark.parametrize('scope,capturing',[(False,False),(True,True)])
def test_decode_mixed_or_capture_never_enters_native(impl,monkeypatch,scope,capturing):
    import torch
    module,instance=impl;instance._tessera_mla_context=(scope,object())
    from contextlib import contextmanager
    from types import SimpleNamespace

    current = torch.device('cuda:0')
    q = SimpleNamespace(shape=(2048,32,512), is_cuda=capturing,
                        device=torch.device('cuda:1' if capturing else 'cpu'))

    @contextmanager
    def device(selected):
        nonlocal current
        previous, current = current, selected
        try:
            yield
        finally:
            current = previous

    def capture():
        assert current == q.device, f'capture query on {current} for {q.device}'
        return True

    monkeypatch.setattr(torch.cuda, 'device', device)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', capture)
    sentinel=object();calls=[]
    monkeypatch.setattr(module.FlashInferMLASparseSM120Impl,'_run_mqa_kernel',lambda self,*args:calls.append(args) or sentinel)
    monkeypatch.setattr(module,'library_for_device',lambda *args:pytest.fail('unsupported route entered native'))
    if capturing:
        assert 'capture' in instance._refusal(q, object(), object())
    else:
        instance._tessera_mla_context = (True, object())
        assert 'device' in instance._refusal(q, object(), object())
        instance._tessera_mla_context = (scope, object())
    assert instance._run_mqa_kernel(q,object(),object()) is sentinel
    assert len(calls)==1 and calls[0][0] is q
    assert current == torch.device('cuda:0')


def test_unknown_stock_source_stays_stock(impl,monkeypatch):
    import torch
    module,instance=impl
    monkeypatch.setattr(torch.cuda,'is_current_stream_capturing',lambda:False)
    monkeypatch.setattr(module,'qualified_source_refusal',lambda:'unknown source')
    sentinel=object()
    monkeypatch.setattr(module.FlashInferMLASparseSM120Impl,'_run_mqa_kernel',lambda self,*args:sentinel)
    class Query:
        shape = (512,32,512)
        device = torch.device('cuda:1')
        is_cuda = True

    from contextlib import nullcontext
    monkeypatch.setattr(torch.cuda, 'device', lambda dev: nullcontext())
    assert instance._refusal(Query(), object(), object()) == 'unknown source'
    assert instance._run_mqa_kernel(Query(),object(),object()) is sentinel


def test_stock_calibrated_non_mg_plan_never_enters_native(impl,monkeypatch):
    import torch
    from types import SimpleNamespace
    from flashinfer.mla._sparse_mla_sm120 import _prepared
    module,instance=impl
    monkeypatch.setattr(instance,'_refusal',lambda *args:None)
    monkeypatch.setattr(torch.cuda,'is_current_stream_capturing',lambda:False)
    monkeypatch.setattr(_prepared,'_functional_plan',lambda *args:SimpleNamespace(plan=SimpleNamespace(inspect=lambda:{'numeric_route':'fp8','implementation':'swapab','merge':'direct','variant':4})))
    monkeypatch.setattr(module,'library_for_device',lambda *args:pytest.fail('non-MG plan entered native'))
    sentinel=object();monkeypatch.setattr(module.FlashInferMLASparseSM120Impl,'_run_mqa_kernel',lambda self,*args:sentinel)
    assert instance._run_mqa_kernel(torch.empty(512,32,512,dtype=torch.bfloat16),object(),object()) is sentinel


@pytest.mark.parametrize('decodes,decode_tokens,prefills,has_prefill,expected',[
    (0,0,1,True,True),(1,1,1,True,False),(1,2048,0,False,False),(0,0,0,False,False)])
def test_prefill_scope_comes_from_metadata_and_is_restored(impl,monkeypatch,decodes,decode_tokens,prefills,has_prefill,expected):
    from types import SimpleNamespace
    module,instance=impl;instance.index_group=object();previous=instance._tessera_mla_context
    seen=[]
    def forward(self,*args):
        seen.append(self._tessera_mla_context[0]);raise RuntimeError('stock forward failed')
    monkeypatch.setattr(module.FlashInferMLASparseSM120Impl,'forward_mqa',forward)
    metadata=SimpleNamespace(num_decodes=decodes,num_decode_tokens=decode_tokens,num_prefills=prefills,prefill=object() if has_prefill else None)
    with pytest.raises(RuntimeError,match='stock forward failed'):instance.forward_mqa(object(),object(),metadata,object())
    assert seen==[expected];assert instance._tessera_mla_context is previous


def test_registration_default_off_does_not_replace_stock(monkeypatch):
    from tessera.serving import mla_sparse_sm120 as module
    backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120
    previous=backend.get_path() if backend.is_overridden() else None
    try:
        backend.clear_override();module.flags.reset_for_tests(module.FLAG);monkeypatch.delenv(module.FLAG,raising=False)
        assert module.install() is False;assert not backend.is_overridden()
    finally:
        backend.clear_override();module.flags.reset_for_tests(module.FLAG)
        if previous:
            from vllm.v1.attention.backends.registry import register_backend
            register_backend(backend,previous)


def test_registration_refuses_competing_override(monkeypatch):
    from tessera.serving import mla_sparse_sm120 as module
    from vllm.v1.attention.backends.registry import register_backend
    backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120
    previous=backend.get_path() if backend.is_overridden() else None
    try:
        backend.clear_override();module.flags.reset_for_tests(module.FLAG);monkeypatch.setenv(module.FLAG,'1')
        monkeypatch.setattr(module,'qualified_source_refusal',lambda:None)
        register_backend(backend,'other.backend.Class')
        with pytest.raises(RuntimeError,match='another stock-backend override'):module.install()
    finally:
        backend.clear_override();module.flags.reset_for_tests(module.FLAG)
        if previous:register_backend(backend,previous)


def test_compiled_forward_keeps_stock_scope_without_gpu_queries(impl,monkeypatch):
    import torch
    module,instance=impl;previous=instance._tessera_mla_context
    monkeypatch.setattr(torch.compiler,'is_compiling',lambda:True)
    monkeypatch.setattr(torch.cuda,'is_current_stream_capturing',lambda:pytest.fail('compiled path queried GPU capture'))
    sentinel=object();monkeypatch.setattr(module.FlashInferMLASparseSM120Impl,'forward_mqa',lambda self,*args:sentinel)
    assert instance.forward_mqa(object(),object(),object(),object()) is sentinel
    assert instance._tessera_mla_context is previous


def test_native_factory_selects_pass_buffers_once_per_device(monkeypatch):
    from contextlib import nullcontext
    from tessera.serving import mla_sparse_sm120 as module
    calls=[]; sentinel=object()
    monkeypatch.setattr(module.torch.cuda,'device',lambda device:nullcontext())
    monkeypatch.setattr(module,'MlaPrefillLibrary',lambda *a,**kw:calls.append((a,kw)) or sentinel)
    module.library_for_device.cache_clear()
    try:
        assert module.library_for_device('cuda:0') is sentinel
        assert module.library_for_device('cuda:0') is sentinel
        assert calls==[((None,),{'p0_buffers':True})]
    finally:
        module.library_for_device.cache_clear()


@pytest.mark.parametrize('reason,schedule',[(None,'mg_mask_skip_pass_buffers'),('decode','stock_mg')])
def test_dispatch_identifies_selected_schedule(impl,monkeypatch,reason,schedule):
    from types import SimpleNamespace
    module,instance=impl;rows=[]
    monkeypatch.setattr(module.torch.compiler,'is_compiling',lambda:False)
    monkeypatch.setattr(module.torch.cuda,'is_current_stream_capturing',lambda:False)
    monkeypatch.setattr(module.telemetry,'emit_route',lambda *a,**kw:rows.append(kw))
    instance._emit(SimpleNamespace(shape=(512,32,512), is_cuda=False),'stock' if reason else 'tessera_mla_prefill_mg_l0',reason)
    assert len(rows)==1
    assert rows[0]['kernel_schedule']==schedule
