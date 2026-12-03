"""Small actual vLLM SM120 implementation gate; no model/serve window."""
from types import SimpleNamespace
from pathlib import Path
import importlib.util
import pytest
import torch
# CUDA markers apply after collection. Guard every declared vLLM prerequisite
# before importing Tessera, without hiding unrelated transitive import failures.
for dependency in (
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
from tessera.serving import mla_sparse_sm120 as module
from tessera.serving import mla_prefill

@pytest.fixture(scope="module")
def workload():
    # Match the repository's file-based experiment loading convention. Do not
    # add the experiment directory to sys.path or expose its generic library.
    path = Path(__file__).resolve().parents[1] / "experiments/mla_prefill/d1_bench.py"
    spec = importlib.util.spec_from_file_location("_mla_prefill_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def native_library():
    # Bind the existing Torch cache to the retained candidate before this gate.
    # Exercise the production factory and forbid any replacement native build.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mla_prefill, 'load',
                      lambda **kw: pytest.fail('runtime gate requires the retained MLA DSO'))
        module.library_for_device.cache_clear()
        try:
            library=module.library_for_device(torch.device('cuda',torch.cuda.current_device()))
            assert library.build.manifest['p0_buffers'] is True
            assert library.build.manifest['p0_wrong_pass'] is False
            yield library
        finally:
            module.library_for_device.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires actual SM121 CUDA runtime')
@pytest.mark.parametrize('T,E',[(512,512),(2048,8192)])
def test_actual_eager_override_matches_stock_and_graph_capture_stays_stock(T,E,monkeypatch,workload,native_library):
    make_cache,make_indices=workload.make_cache,workload.make_indices
    HEADS,D_LATENT=workload.HEADS,workload.D_LATENT
    module.flags.reset_for_tests(module.FLAG);monkeypatch.setenv(module.FLAG,'1')
    assert module.qualified_source_refusal() is None
    library=native_library
    assert module.library_for_device(torch.device('cuda',torch.cuda.current_device())) is library
    impl=object.__new__(module.TesseraMLASparseSM120Impl)
    impl.num_heads=32;impl.kv_lora_rank=512;impl.qk_nope_head_dim=256;impl.qk_rope_head_dim=0
    impl.kv_scale_format='arbitrary_fp32';impl.scale=1/16;impl._workspace_buffer=None
    impl._tessera_mla_context=(True,SimpleNamespace(prefix='runtime_gpu.mla'))
    gen=torch.Generator(device='cuda').manual_seed(1000+E+100000*T)
    kv=make_cache(E,gen,'cuda');indices=make_indices(E,T,gen,'cuda','pools')
    q=(torch.randn(T,HEADS,D_LATENT,generator=gen,device='cuda')*2).to(torch.bfloat16)
    assert impl._refusal(q,kv,indices) is None
    stock=module.FlashInferMLASparseSM120Impl._run_mqa_kernel(impl,q,kv,indices)
    calls=[];original=library.call
    monkeypatch.setattr(library,'call',lambda *args:calls.append(args[0]) or original(*args))
    candidate=impl._run_mqa_kernel(q,kv,indices);torch.cuda.synchronize()
    assert calls==[1]
    assert torch.equal(candidate.view(torch.uint8),stock.view(torch.uint8))
    calls.clear()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):captured=impl._run_mqa_kernel(q,kv,indices)
    graph.replay();torch.cuda.synchronize()
    assert not calls, 'capture entered L0 instead of unchanged stock'
    assert torch.equal(captured.view(torch.uint8),stock.view(torch.uint8))
    module.flags.reset_for_tests(module.FLAG)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires actual SM121 CUDA runtime')
@pytest.mark.parametrize("variant", [0, 1])
def test_c_abi_launch_layout(variant, workload, native_library):
    from functools import partial
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla as stock

    gen = torch.Generator(device="cuda").manual_seed(2108)
    tokens, entries = 65, 128
    kv = workload.make_cache(entries, gen, "cuda")  # Includes an extra backing page.
    indices = workload.make_indices(entries, tokens, gen, "cuda", "pools")
    q = torch.randn(tokens, workload.HEADS, workload.D_LATENT, device="cuda",
                    dtype=torch.bfloat16, generator=gen)
    ref = torch.empty_like(q)
    ref_lse = torch.empty(q.shape[:2], device="cuda")
    ws = torch.zeros(128 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    workload.call(partial(stock, lse=ref_lse, return_lse=True, return_lse_base="base2"),
                  q, kv, indices, ref, ws)

    # Use a pitched LSE and an index address that meets only the variant's minimum.
    if variant == 0:
        storage = torch.empty(indices.numel() + 1, device="cuda", dtype=indices.dtype)
        indices = storage[1:].view_as(indices).copy_(indices)
    out = torch.full_like(q, float("nan"))
    lse = torch.full((tokens, workload.HEADS + 1), float("nan"), device="cuda")[:, :-1]
    pointers = dict(q=q.data_ptr(), kv=kv.data_ptr(), indices=indices.data_ptr(),
                    output=out.data_ptr(), out_lse=lse.data_ptr())
    page, row = kv.shape[1:]
    pitch = page * row

    def launch(*, page_size=page, row_stride=row, page_stride=pitch, lse_stride=lse.stride(0),
               **byte_offsets):
        ptr = pointers | {name: None if offset is None else pointers[name] + offset
                          for name, offset in byte_offsets.items()}
        return native_library.launch(
            variant, ptr["q"], ptr["kv"], ptr["indices"], ptr["output"], ptr["out_lse"],
            workload.SM_SCALE, 1.0, tokens, indices.shape[1], page_size, page_stride,
            lse_stride, row_stride, torch.cuda.current_stream().cuda_stream)

    assert launch() == 0
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32))

    def require_refusal(cases):
        # Discard the graph. A missing guard must never execute a malformed launch.
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            results = [(args, launch(**args)) for args in cases]
        assert all(rc == -1 for _, rc in results), "\n".join(
            f"{args}: rc={rc}, expected -1" for args, rc in results)

    offsets = dict(q=8, kv=8, indices=8 if variant else 2, output=8, out_lse=2)
    require_refusal([
        *(dict(page_stride=n) for n in (pitch + 16, pitch - 16, 0)),
        *(dict(page_size=n, page_stride=n * row) for n in (32, 128)),
        *(dict(row_stride=n, page_stride=page * n) for n in (672, 512, 0)),
        *(dict(lse_stride=n) for n in (16, 31, 0)),
        *({name: None} for name in pointers),
        *({name: offset} for name, offset in offsets.items()),
    ])
