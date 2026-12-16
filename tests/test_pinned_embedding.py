"""Discrete-GPU auto-topology UVA mapped pinned-host input embedding tests."""
from __future__ import annotations

import gc
import hashlib
import mmap
import pickle
import re
import sys
import types
from types import SimpleNamespace
import weakref

import pytest

torch = pytest.importorskip("torch")


def _fake_torch(*, available: bool = True, hip: str | None = None, props=None, cudart=None):
    class _Cuda:
        @staticmethod
        def is_available():
            return available

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def get_device_properties(idx):
            if isinstance(props, Exception):
                raise props
            return props

        @staticmethod
        def cudart():
            if isinstance(cudart, Exception):
                raise cudart
            return cudart

    return SimpleNamespace(
        device=torch.device,
        version=SimpleNamespace(cuda=None if hip else "13.0", hip=hip),
        cuda=_Cuda,
    )


def test_host_topology_fail_closed_across_platforms():
    from tessera.serving.host_topology import detect_host_topology

    probe_calls = []

    def ok_probe(backend, device_index, cudart):
        probe_calls.append((backend, device_index))
        return True, "mapped host registration verified"

    def fail_probe(backend, device_index, cudart):
        probe_calls.append((backend, device_index))
        return False, "cudaHostRegister(Mapped) returned error 304"

    # 1. Discrete NVIDIA CUDA GPU -> admitted.
    t_cuda_disc = _fake_torch(props=SimpleNamespace(name="RTX 4070", is_integrated=0, major=8, minor=9))
    topo = detect_host_topology("cuda:0", torch_module=t_cuda_disc, map_probe=ok_probe)
    assert topo.backend == "cuda"
    assert topo.is_integrated is False
    assert topo.can_map_host_memory is True
    assert topo.discrete_mapped_host is True
    assert probe_calls == [("cuda", 0)]

    # 2. UMA NVIDIA GPU (DGX Spark GB10: is_integrated=1) -> refused WITHOUT probing host mapping.
    probe_calls.clear()
    t_spark = _fake_torch(props=SimpleNamespace(name="NVIDIA GB10", is_integrated=1, major=12, minor=1))
    topo = detect_host_topology("cuda:0", torch_module=t_spark, map_probe=ok_probe)
    assert topo.backend == "cuda"
    assert topo.is_integrated is True
    assert topo.discrete_mapped_host is False
    assert "unified memory" in topo.reason.lower()
    assert probe_calls == []

    # 3. Discrete CUDA GPU whose mapped host probe fails -> fail closed.
    topo = detect_host_topology("cuda:0", torch_module=t_cuda_disc, map_probe=fail_probe)
    assert topo.backend == "cuda"
    assert topo.is_integrated is False
    assert topo.can_map_host_memory is False
    assert topo.discrete_mapped_host is False

    # 4. Discrete AMD ROCm GPU (RX 9070 XT gfx1201: is_integrated=0) -> admitted.
    probe_calls.clear()
    t_rocm_disc = _fake_torch(
        hip="7.2.4",
        props=SimpleNamespace(name="Radeon RX 9070 XT", gcnArchName="gfx1201", is_integrated=0),
    )
    topo = detect_host_topology("cuda:0", torch_module=t_rocm_disc, map_probe=ok_probe)
    assert topo.backend == "hip"
    assert topo.is_integrated is False
    assert topo.can_map_host_memory is True
    assert topo.discrete_mapped_host is True
    assert probe_calls == [("hip", 0)]

    # 5. UMA AMD ROCm APU (Strix Halo gfx1151: is_integrated=1) -> refused WITHOUT probing.
    probe_calls.clear()
    t_strix = _fake_torch(
        hip="7.2.4",
        props=SimpleNamespace(name="Radeon 8060S", gcnArchName="gfx1151", is_integrated=1),
    )
    topo = detect_host_topology("cuda:0", torch_module=t_strix, map_probe=ok_probe)
    assert topo.backend == "hip"
    assert topo.is_integrated is True
    assert topo.discrete_mapped_host is False
    assert probe_calls == []

    # 6. Apple Silicon MPS -> always UMA, refused.
    topo = detect_host_topology("mps", torch_module=t_cuda_disc, map_probe=ok_probe)
    assert topo.backend == "mps"
    assert topo.is_integrated is True
    assert topo.discrete_mapped_host is False

    # 7. CPU / unavailable runtime / missing is_integrated / exception -> all fail closed.
    assert detect_host_topology("cpu", torch_module=t_cuda_disc, map_probe=ok_probe).discrete_mapped_host is False
    t_unavail = _fake_torch(available=False)
    assert detect_host_topology("cuda:0", torch_module=t_unavail, map_probe=ok_probe).discrete_mapped_host is False
    t_missing = _fake_torch(props=SimpleNamespace(name="Unknown"))
    assert detect_host_topology("cuda:0", torch_module=t_missing, map_probe=ok_probe).discrete_mapped_host is False
    t_boom = _fake_torch(props=RuntimeError("driver query failed"))
    topo_boom = detect_host_topology("cuda:0", torch_module=t_boom, map_probe=ok_probe)
    assert topo_boom.discrete_mapped_host is False
    assert "driver query failed" in topo_boom.reason


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dlpack_mapped_view_is_zero_copy_and_releases_owner_on_gc(dtype):
    from tessera.serving.pinned_embedding import _LIVE_DL_CAPSULES, _dlpack_tensor_from_ptr

    rows, cols = 32, 64
    elem = torch.empty((), dtype=dtype).element_size()
    nbytes = rows * cols * elem
    mm = mmap.mmap(-1, nbytes)
    host = torch.frombuffer(mm, dtype=dtype, count=rows * cols).reshape(rows, cols)
    gen = torch.Generator().manual_seed(7)
    host.copy_(torch.randn(rows, cols, generator=gen, dtype=torch.float32).to(dtype))

    class _Owner:
        pass

    owner = _Owner()
    finalized = []
    weakref.finalize(owner, finalized.append, True)
    before = len(_LIVE_DL_CAPSULES)

    # DLDeviceType.kDLCPU = 1 exercises the exact C DLManagedTensor + PyCapsule + ATen::fromDLPack ABI.
    view = _dlpack_tensor_from_ptr(
        host.data_ptr(), (rows, cols), dtype, device_type=1, device_id=0, owner=owner,
    )
    assert len(_LIVE_DL_CAPSULES) == before + 1
    assert view.data_ptr() == host.data_ptr()
    assert view.dtype == dtype and tuple(view.shape) == (rows, cols) and view.stride() == (cols, 1)

    ids = torch.tensor([[0, 7, 31], [15, 2, 16]], dtype=torch.int64)
    assert torch.equal(torch.nn.functional.embedding(ids, view), host[ids])

    # Shared memory proof: mutating the host buffer is immediately visible through the DLPack view.
    host[3, 5] = 1.5
    assert view[3, 5].item() == host[3, 5].item()

    # Releasing view invokes DLManagedTensor.deleter and releases the owner with zero leaks.
    del owner
    assert not finalized
    del view
    gc.collect()
    assert finalized == [True]
    assert len(_LIVE_DL_CAPSULES) == before
    del host
    mm.close()


def test_dlpack_surviving_tensor_exits_cleanly_without_atexit_segfault():
    """Live DLPack tensors still referenced at Py_FinalizeEx must not segfault on exit."""
    import subprocess

    script = (
        "import mmap, torch\n"
        "from tessera.serving.host_topology import DL_DEVICE_CPU, dlpack_tensor_from_ptr\n"
        "mm = mmap.mmap(-1, 4096)\n"
        "host = torch.frombuffer(mm, dtype=torch.bfloat16, count=16).reshape(2, 8)\n"
        "host.fill_(1.25)\n"
        "leaked_view = dlpack_tensor_from_ptr(\n"
        "    host.data_ptr(), (2, 8), torch.bfloat16,\n"
        "    device_type=DL_DEVICE_CPU, device_id=0, owner=(mm, host),\n"
        ")\n"
        "assert leaked_view[0, 0].item() == 1.25\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"process exited with {proc.returncode}: {proc.stderr}"


def _make_vpe_layer(rank: int, start: int, stop: int, *, tp: int = 1,
                    vocab: int = 96, hidden: int = 64, padded: int = 128):
    base = sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].VocabParallelEmbedding

    class _VPE(base):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.org_vocab_size = vocab
            self.num_embeddings = vocab
            self.embedding_dim = hidden
            self.tp_size = tp
            self.tp_rank = rank
            self.num_embeddings_padded = padded
            self.num_embeddings_per_partition = padded // tp
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=start,
                org_vocab_end_index=stop,
            )
            self.quant_method = None

        def weight_loader(self, param, loaded_weight):
            if stop > start:
                param.data[: stop - start].copy_(loaded_weight[start:stop])

        def forward(self, input_):
            mask = (input_ < start) | (input_ >= stop)
            masked = input_ - start
            masked = torch.where(mask, torch.zeros_like(masked), masked)
            out = self.quant_method.embedding(self, masked)
            return out.masked_fill(mask.unsqueeze(-1), 0)

    return _VPE()


def _install_fake_vllm(monkeypatch, *, tie_word_embeddings=False, vocab_size=96, hidden_size=64,
                       device="cuda:0", target_arch="Qwen4MoeForConditionalGeneration",
                       draft_arch="Qwen4ExpMTP"):
    class QuantizationConfig:
        pass

    class QuantizeMethodBase:
        pass

    class VocabParallelEmbedding(torch.nn.Module):
        def __init__(self, num_embeddings, embedding_dim, params_dtype=None,
                     org_num_embeddings=None, padding_size=64, quant_config=None, prefix=""):
            super().__init__()
            self.arguments = (num_embeddings, embedding_dim, params_dtype,
                              org_num_embeddings, padding_size, quant_config, prefix)

    class ParallelLMHead(VocabParallelEmbedding):
        pass

    class LinearBase(torch.nn.Module):
        pass

    class UnquantizedLinearMethod:
        pass

    for name in (
        "vllm",
        "vllm.config",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.base_config",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    base_mod = sys.modules["vllm.model_executor.layers.quantization.base_config"]
    base_mod.QuantizationConfig = QuantizationConfig
    base_mod.QuantizeMethodBase = QuantizeMethodBase
    sys.modules["vllm.model_executor.layers.linear"].LinearBase = LinearBase
    sys.modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = UnquantizedLinearMethod
    vpe_mod = sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"]
    vpe_mod.VocabParallelEmbedding = VocabParallelEmbedding
    vpe_mod.ParallelLMHead = ParallelLMHead

    text_attrs = {"vocab_size": vocab_size, "hidden_size": hidden_size}
    if tie_word_embeddings is not ...:
        text_attrs["tie_word_embeddings"] = tie_word_embeddings
    text_cfg = SimpleNamespace(**text_attrs)
    hf_cfg = SimpleNamespace(architectures=[target_arch], text_config=text_cfg)
    if tie_word_embeddings is not ...:
        hf_cfg.tie_word_embeddings = tie_word_embeddings
    target_model_cfg = SimpleNamespace(hf_config=hf_cfg, hf_text_config=text_cfg)
    draft_model_cfg = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[draft_arch]),
        hf_text_config=SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size),
    )
    active = SimpleNamespace(
        quant_config=None,
        model_config=target_model_cfg,
        device_config=SimpleNamespace(device=device),
        speculative_config=SimpleNamespace(method="mtp", draft_model_config=draft_model_cfg),
    )
    sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: active
    return active, target_model_cfg, draft_model_cfg, VocabParallelEmbedding, ParallelLMHead


def test_pinned_host_embedding_forward_tp_negative_views_bounds_and_shared_mtp(monkeypatch):
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology
    from tessera.serving.telemetry import read_route

    _install_fake_vllm(monkeypatch, tie_word_embeddings=False, vocab_size=96, hidden_size=64, device="cpu")
    discrete_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
    )
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete_topo)

    gen = torch.Generator().manual_seed(11)
    reference = torch.randn(96, 64, generator=gen, dtype=torch.float32).bfloat16()

    # TP=2 across two ranks plus a padding-only rank (start==stop==96).
    ranks = []
    for r, (start, stop) in enumerate(((0, 64), (64, 96), (96, 96))):
        layer = _make_vpe_layer(r, start, stop, tp=3, vocab=96, hidden=64, padded=192)
        method = pe.build_pinned_embedding_method(
            "language_model.model.embed_tokens", layer, target_device=torch.device("cpu"),
        )
        layer.quant_method = method
        method.create_weights(
            layer, 64, [64], 64, 192, torch.bfloat16, layer.weight_loader,
        )
        assert layer.weight.device.type == "cpu"
        assert layer.weight.output_dim == 0 and layer.weight.input_dim == 1
        layer.weight.weight_loader(layer.weight, reference)
        method.process_weights_after_loading(layer)
        assert not hasattr(layer, "weight")
        assert list(layer.parameters()) == []
        assert list(layer.buffers()) == []
        assert list(method.resident_tensors(layer)) == []
        host_tensors = list(method.pinned_host_tensors(layer))
        if stop > start:
            assert len(host_tensors) == 1 and host_tensors[0][1].device.type == "cpu"
        else:
            assert host_tensors == []
        ranks.append((layer, method))

    # M=1 decode, M=2 MTP decode, prefill (2, 4), empty (0,), and lazy-negative view.
    neg_ids = torch._neg_view(torch.tensor([-5, -95], dtype=torch.int64))
    assert neg_ids.is_neg()
    for ids in (
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([7, 75], dtype=torch.int32),
        torch.tensor([[0, 63, 64, 95], [12, 31, 70, 1]], dtype=torch.int64),
        torch.empty((0,), dtype=torch.int32),
        neg_ids,
    ):
        reduced = sum(layer(ids) for layer, _ in ranks)
        expected = reference[ids.resolve_neg().long()]
        assert torch.equal(reduced, expected)

    # Shared target <-> Qwen4ExpMTP drafter module reference works without .weight.
    draft_model = SimpleNamespace(embed_tokens=ranks[0][0])
    assert torch.equal(draft_model.embed_tokens(torch.tensor([3, 19], dtype=torch.int32)),
                       reference[torch.tensor([3, 19])])

    # Route telemetry records served pinned-host gather.
    route = read_route(ranks[0][0])
    assert route["state"] == "served"
    assert route["kind"] == pe.PINNED_EMBEDDING_KIND
    assert route["decoder"] == pe.PINNED_EMBEDDING_DECODER
    assert route["symbol"] == "PinnedHostEmbedding.forward"

    # Cannot project a tied output head.
    with pytest.raises(ValueError, match="cannot project a tied output head"):
        ranks[0][1].apply(ranks[0][0], torch.zeros(2, 64, dtype=torch.bfloat16))

    # Out-of-range global IDs are refused.
    for bad in (torch.tensor([-1], dtype=torch.int64), torch.tensor([96], dtype=torch.int64)):
        with pytest.raises(RuntimeError, match="outside vocabulary"):
            ranks[0][0](bad)

    # Tied vocabulary is refused.
    _install_fake_vllm(monkeypatch, tie_word_embeddings=True, vocab_size=96, hidden_size=64, device="cpu")
    tied_layer = _make_vpe_layer(0, 0, 96, tp=1, vocab=96, hidden=64, padded=128)
    with pytest.raises(ValueError, match="untied"):
        pe.build_pinned_embedding_method("language_model.model.embed_tokens", tied_layer)


def test_pinned_host_embedding_load_self_check_fails_closed_on_corruption(monkeypatch):
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    _install_fake_vllm(monkeypatch, tie_word_embeddings=False, vocab_size=32, hidden_size=16, device="cpu")
    discrete_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
    )
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete_topo)

    # Simulate a broken mapped view returning zeros while host_weight has nonzero data.
    unregistered = []

    def bad_map(alloc, device, topo):
        alloc._unregister = lambda: unregistered.append(True)
        return torch.zeros_like(alloc.host_weight)

    monkeypatch.setattr(pe, "_map_allocation_for_device", bad_map)

    layer = _make_vpe_layer(0, 0, 32, tp=1, vocab=32, hidden=16, padded=64)
    method = pe.build_pinned_embedding_method(
        "language_model.model.embed_tokens", layer, target_device=torch.device("cpu"),
    )
    method.create_weights(layer, 16, [64], 16, 64, torch.bfloat16, layer.weight_loader)
    layer.weight.weight_loader(layer.weight, torch.ones(32, 16, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="self-check failed"):
        method.process_weights_after_loading(layer)
    assert unregistered == [True]


@pytest.mark.parametrize("call_style", ["keyword", "positional"])
def test_auto_topology_dispatch_and_constructor_hook_precedence(monkeypatch, call_style):
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    active, target_model_cfg, draft_model_cfg, VocabParallelEmbedding, ParallelLMHead = _install_fake_vllm(
        monkeypatch, tie_word_embeddings=False, vocab_size=96, hidden_size=64, device="cuda:0",
    )

    discrete_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="discrete RTX",
    )
    uma_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=True,
        can_map_host_memory=None, discrete_mapped_host=False, reason="unified memory GPU (is_integrated=1)",
    )
    current_topo = [discrete_topo]
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: current_topo[0])

    class Config:
        embed_placement = {}

        def __init__(self, schemes=None, *, tied_scheme=None):
            self.target_scheme = dict(schemes or {})
            self._tied_scheme = tied_scheme

        def _module_lookup(self, prefix):
            return prefix, self.target_scheme, ()

        def embed_placement_for(self, prefix):
            return None

    pe.install(Config)
    wrapped = VocabParallelEmbedding.__init__
    pe.install(Config)
    assert VocabParallelEmbedding.__init__ is wrapped

    def build_vpe(cls, rows, cols, *, quant_config=None, prefix=""):
        if call_style == "positional":
            return cls(rows, cols, torch.bfloat16, None, 64, quant_config, prefix)
        return cls(rows, cols, params_dtype=torch.bfloat16, quant_config=quant_config, prefix=prefix)

    # 1. Verified discrete GPU + untied passthrough BF16 -> auto-injected for named AND anonymous (claim-once)!
    cfg_named = Config({"language_model.model.layers.0.self_attn.qkv_proj": {"structure": "dense"}})
    active.quant_config = cfg_named
    named = build_vpe(VocabParallelEmbedding, 96, 64, prefix="language_model.model.embed_tokens")
    assert named.arguments[5] is cfg_named and named.arguments[6] == "language_model.model.embed_tokens"

    cfg_anon = Config({"language_model.model.layers.0.self_attn.qkv_proj": {"structure": "dense"}})
    active.quant_config = cfg_anon
    first = build_vpe(VocabParallelEmbedding, 96, 64, prefix="")
    assert first.arguments[5] is cfg_anon and first.arguments[6] == pe.ANONYMOUS_EMBEDDING_PREFIX
    second = build_vpe(VocabParallelEmbedding, 96, 64, prefix="")
    assert second.arguments[5] is None and second.arguments[6] == ""

    # 2. UMA GPU (DGX Spark / Strix Halo) -> stays stock VRAM-resident!
    current_topo[0] = uma_topo
    active.quant_config = Config({"language_model.model.layers.0.self_attn.qkv_proj": {"structure": "dense"}})
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="language_model.model.embed_tokens").arguments[5] is None
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None

    # 3. Back on discrete GPU: STRUCTURE_EMBEDDING (EmbeddingShard) ALWAYS wins!
    current_topo[0] = discrete_topo
    active.quant_config = Config({
        "language_model.model.embed_tokens": {"structure": "embedding_gather", "rows": 96, "columns": 64},
    })
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="language_model.model.embed_tokens").arguments[5] is None
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None

    # 4. Tied vocab, ParallelLMHead, wrong shape, and MTP draft (identity + arch copy) -> never hijacked!
    active.quant_config = Config({}, tied_scheme={"structure": "tied_vocab"})
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="model.embed_tokens").arguments[5] is None

    active.quant_config = Config({"model.layers.0.self_attn.qkv_proj": {"structure": "dense"}})
    assert build_vpe(ParallelLMHead, 96, 64, prefix="lm_head").arguments[5] is None
    assert build_vpe(ParallelLMHead, 96, 64, prefix="").arguments[5] is None
    assert build_vpe(VocabParallelEmbedding, 128, 64, prefix="").arguments[5] is None

    active.model_config = draft_model_cfg
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="language_model.model.embed_tokens").arguments[5] is None
    for draft_arch in ("Qwen4ExpMTP", "Glm5NextMTPModel"):
        active.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[draft_arch], tie_word_embeddings=False),
            hf_text_config=SimpleNamespace(vocab_size=96, hidden_size=64, tie_word_embeddings=False),
        )
        assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None
        assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="language_model.model.embed_tokens").arguments[5] is None

    # 5. Live tie_word_embeddings=True or missing -> never hijacked.
    active.model_config = target_model_cfg
    active.model_config.hf_config.tie_word_embeddings = True
    active.model_config.hf_text_config.tie_word_embeddings = True
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="language_model.model.embed_tokens").arguments[5] is None


def test_tessera_config_get_quant_method_routes_discrete_vs_uma(monkeypatch):
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    active, _target, _draft, VocabParallelEmbedding, ParallelLMHead = _install_fake_vllm(
        monkeypatch, tie_word_embeddings=False, vocab_size=96, hidden_size=64, device="cuda:0",
    )
    lane.reset_for_tests()
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    sys.modules.pop("tessera.serving.config", None)
    try:
        from tessera.serving.config import TesseraConfig

        discrete_topo = HostMemoryTopology(
            device="cuda:0", backend="cuda", is_integrated=False,
            can_map_host_memory=True, discrete_mapped_host=True, reason="discrete RTX",
        )
        uma_topo = HostMemoryTopology(
            device="cuda:0", backend="cuda", is_integrated=True,
            can_map_host_memory=None, discrete_mapped_host=False, reason="unified memory GPU (is_integrated=1)",
        )

        cfg = TesseraConfig(
            {},
            ("language_model.model.embed_tokens", "language_model.lm_head"),
            {"quant_method": "tessera", "config_groups": {},
             "ignore": ["language_model.model.embed_tokens", "language_model.lm_head"]},
        )
        active.quant_config = cfg
        active.additional_config = {}
        vpe = VocabParallelEmbedding(96, 64, prefix="language_model.model.embed_tokens")
        vpe.org_vocab_size = 96
        vpe.num_embeddings = 96
        vpe.embedding_dim = 64
        vpe.tp_size = 1
        vpe.tp_rank = 0
        vpe.num_embeddings_padded = 128
        vpe.num_embeddings_per_partition = 128
        vpe.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=96)

        head = ParallelLMHead(96, 64, prefix="language_model.lm_head")

        # On verified discrete GPU -> PinnedHostEmbeddingMethod; head stays None.
        monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete_topo)
        method = cfg.get_quant_method(vpe, "language_model.model.embed_tokens")
        assert method is not None and type(method).__name__ == "PinnedHostEmbeddingMethod"
        assert cfg.get_quant_method(head, "language_model.lm_head") is None

        pinned_key = repr(active.additional_config)
        # On UMA GPU (DGX Spark / Strix Halo) -> returns None (stock VRAM-resident).
        monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: uma_topo)
        assert cfg.get_quant_method(vpe, "language_model.model.embed_tokens") is None
        assert repr(active.additional_config) != pinned_key
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_endpoint_runtime_accounts_zero_vram_and_exact_pinned_host_bytes(monkeypatch):
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.endpoint_runtime import resident_bytes, storage_observation
    from tessera.serving.host_topology import HostMemoryTopology

    _install_fake_vllm(monkeypatch, tie_word_embeddings=False, vocab_size=96, hidden_size=64, device="cpu")
    discrete_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
    )
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete_topo)

    gen = torch.Generator().manual_seed(23)
    table = torch.randn(96, 64, generator=gen, dtype=torch.float32).bfloat16()
    embed = _make_vpe_layer(0, 0, 96, tp=1, vocab=96, hidden=64, padded=128)
    method = pe.build_pinned_embedding_method(
        "language_model.model.embed_tokens", embed, target_device=torch.device("cpu"),
    )
    embed.quant_method = method
    method.create_weights(embed, 64, [128], 64, 128, torch.bfloat16, embed.weight_loader)
    embed.weight.weight_loader(embed.weight, table)
    method.process_weights_after_loading(embed)

    lm_head = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
    head_bytes = lm_head.weight.untyped_storage().nbytes()

    model = torch.nn.Module()
    lm = torch.nn.Module()
    inner = torch.nn.Module()
    inner.embed_tokens = embed
    lm.model = inner
    lm.lm_head = lm_head
    model.language_model = lm

    obs = storage_observation(model)
    # 0 B VRAM charged for pinned-host embed_tokens; only lm_head counts toward unique_resident_bytes!
    assert obs["unique_resident_bytes"] == head_bytes
    assert "vocab_tables" not in obs
    pinned_obs = obs["pinned_host_embedding"]
    assert pinned_obs["owner_id"] == id(embed)
    assert pinned_obs["vram_bytes"] == 0
    assert pinned_obs["pinned_host_bytes"] == 96 * 64 * 2
    assert pinned_obs["shape"] == [96, 64]
    assert pinned_obs["dtype"] == "torch.bfloat16"
    assert pinned_obs["topology"]["discrete_mapped_host"] is True

    res = resident_bytes(model)
    assert "parameter:language_model.model.embed_tokens.weight" not in res
    pinned_key = "pinned_host:language_model.model.embed_tokens:weight"
    assert pinned_key in res
    expected_sha = hashlib.sha256(table.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    assert res[pinned_key]["bytes"] == 96 * 64 * 2
    assert res[pinned_key]["sha256"] == expected_sha


    # Nested Qwen4 path (model.language_model.embed_tokens) must also be recognized.
    nested = torch.nn.Module()
    nested_model = torch.nn.Module()
    nested_lm = torch.nn.Module()
    nested_lm.embed_tokens = embed
    nested_model.language_model = nested_lm
    nested.model = nested_model
    nested.lm_head = lm_head
    nested_obs = storage_observation(nested)
    assert nested_obs["unique_resident_bytes"] == head_bytes
    assert nested_obs["pinned_host_embedding"]["owner_id"] == id(embed)
    assert nested_obs["pinned_host_embedding"]["vram_bytes"] == 0
    assert nested_obs["pinned_host_embedding"]["pinned_host_bytes"] == 96 * 64 * 2


def test_pinned_embedding_resolves_unindexed_cuda_device_for_nonzero_tp_rank(monkeypatch):
    """P1-1: torch.device('cuda') without an index must resolve current_device() for rank >= 1."""
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    _install_fake_vllm(
        monkeypatch, tie_word_embeddings=False, vocab_size=64, hidden_size=16,
        device=torch.device("cuda"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    seen_topo_devices = []
    discrete_rank1 = HostMemoryTopology(
        device="cuda:1", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
    )

    def spy_detect(dev, *a, **kw):
        seen_topo_devices.append(dev)
        return discrete_rank1

    monkeypatch.setattr(pe, "detect_host_topology", spy_detect)

    seen_dlpack = []
    fake_cudart = SimpleNamespace(
        cudaHostRegister=lambda ptr, size, flags: 0,
        cudaHostUnregister=lambda ptr: 0,
    )
    monkeypatch.setattr(torch.cuda, "cudart", lambda: fake_cudart)
    monkeypatch.setattr(pe, "resolve_mapped_device_pointer", lambda ptr, backend: ptr)

    def spy_dlpack(data_ptr, shape, dtype, *, device_type, device_id, owner, **_kw):
        seen_dlpack.append((device_type, device_id))
        return torch.frombuffer(owner._mm, dtype=dtype, count=shape[0] * shape[1]).reshape(shape)

    monkeypatch.setattr(pe, "_dlpack_tensor_from_ptr", spy_dlpack)

    layer = _make_vpe_layer(1, 32, 64, tp=2, vocab=64, hidden=16, padded=64)
    method = pe.build_pinned_embedding_method("language_model.model.embed_tokens", layer)
    assert seen_topo_devices == [torch.device("cuda", 1)]

    alloc = pe._PinnedHostAllocation(32, 16, torch.bfloat16)
    try:
        pe._map_allocation_for_device(alloc, torch.device("cuda"), discrete_rank1)
    finally:
        alloc.close()
    assert seen_dlpack == [(pe._DL_DEVICE_CUDA, 1)]

    # Verify method builds PinnedHostEmbedding targeting cuda:1 (not unindexed cuda or cuda:0).
    assert method is not None


def test_pinned_embedding_method_requires_device_loading_false_and_handles_v028_and_v030_loaders(
    monkeypatch,
):
    """P1-2: declares requires_device_loading=False and survives both v0.30+ and v0.28 loaders."""
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    _install_fake_vllm(monkeypatch, tie_word_embeddings=False, vocab_size=64, hidden_size=16, device="cpu")
    discrete_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
    )
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete_topo)

    gen = torch.Generator().manual_seed(41)
    ref = torch.randn(64, 16, generator=gen, dtype=torch.float32).bfloat16()
    ids = torch.tensor([0, 17, 63], dtype=torch.int64)

    for honor_flag in (True, False):
        layer = _make_vpe_layer(0, 0, 64, tp=1, vocab=64, hidden=16, padded=64)
        method = pe.build_pinned_embedding_method(
            "language_model.model.embed_tokens", layer, target_device=torch.device("cpu"),
        )
        assert getattr(method, "requires_device_loading", None) is False
        layer.quant_method = method
        method.create_weights(layer, 16, [64], 16, 64, torch.bfloat16, layer.weight_loader)
        layer.weight.weight_loader(layer.weight, ref)
        moved = []
        if not (honor_flag and getattr(method, "requires_device_loading", True) is False):
            # Simulate vLLM v0.28 device_loading_context unconditionally copying parameter storage.
            moved.append(layer.weight.data.clone())
            layer.weight.data = moved[-1]
        method.process_weights_after_loading(layer)
        assert not hasattr(layer, "weight")
        assert list(method.resident_tensors(layer)) == []
        assert torch.equal(layer(ids), ref[ids])
        assert bool(moved) == (not honor_flag)


@pytest.mark.parametrize("backend,library,symbol", [
    ("hip", "libamdhip64.so", "hipHostGetDevicePointer"),
    ("cuda", "libcudart.so", "cudaHostGetDevicePointer"),
])
def test_mapped_pointer_uses_only_the_loaded_runtime(monkeypatch, backend, library, symbol):
    import ctypes
    import os
    from unittest.mock import Mock, call
    from tessera.serving.host_topology import resolve_mapped_device_pointer

    def resolve(out, host, flags):
        assert (host.value, flags.value) == (0x1000, 0)
        out._obj.value = 0x2000
        return 0

    runtime = SimpleNamespace(**{symbol: resolve})
    mode = os.RTLD_NOLOAD | os.RTLD_LAZY
    lookup = [call(None), call(library, mode=mode)]
    cdll = Mock(side_effect=[SimpleNamespace(), runtime])
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    assert resolve_mapped_device_pointer(0x1000, backend) == 0x2000
    assert cdll.call_args_list == lookup
    assert not cdll.call_args.kwargs["mode"] & os.RTLD_GLOBAL

    for failure in (OSError("not loaded"), SimpleNamespace()):
        cdll.reset_mock()
        cdll.side_effect = [SimpleNamespace(), failure]
        with pytest.raises(RuntimeError, match=symbol):
            resolve_mapped_device_pointer(0x1000, backend)
        assert cdll.call_args_list == lookup

    monkeypatch.delattr(os, "RTLD_NOLOAD")
    cdll.reset_mock()
    cdll.side_effect = [runtime, SimpleNamespace(), OSError("no process handle")]
    assert resolve_mapped_device_pointer(0x1000, backend) == 0x2000
    for _ in range(2):
        with pytest.raises(RuntimeError, match=symbol):
            resolve_mapped_device_pointer(0x1000, backend)
    assert cdll.call_args_list == [call(None)] * 3


def test_resolve_mapped_device_pointer_and_probe_fail_closed_without_symbol_or_bad_readback(
    monkeypatch,
):
    """P1-4: refuse unverified host_ptr fallback and verify a live 1-row device read in probe."""
    import ctypes
    from tessera.serving import host_topology as ht

    # Nonzero runtime return code or NULL pointer MUST fail closed.
    def bad_rc(out_ptr, _host_ptr, _flags):
        return 304

    def null_ptr(out_ptr, _host_ptr, _flags):
        out_ptr._obj.value = 0
        return 0

    for fn in (bad_rc, null_ptr):
        monkeypatch.setattr(ctypes, "CDLL", lambda *_a, _f=fn, **_kw: SimpleNamespace(
            cudaHostGetDevicePointer=_f,
        ))
        with pytest.raises(RuntimeError, match="failed|refusing"):
            ht.resolve_mapped_device_pointer(0x100000, "cuda")

    # _probe_mapped_host_memory must execute a live 1-row device read and reject mismatches.
    unregistered = []
    fake_cudart = SimpleNamespace(
        cudaHostRegister=lambda ptr, size, flags: 0,
        cudaHostUnregister=lambda ptr: unregistered.append(ptr) or 0,
    )
    monkeypatch.setattr(ht, "resolve_mapped_device_pointer", lambda ptr, backend: ptr)

    class _FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def synchronize(_idx=None):
            return None

    class _FakeTorch:
        bfloat16 = torch.bfloat16
        int64 = torch.int64
        nn = torch.nn
        cuda = _FakeCuda

        @staticmethod
        def frombuffer(*args, **kwargs):
            return torch.frombuffer(*args, **kwargs)

        @staticmethod
        def tensor(*args, **kwargs):
            return torch.tensor(*args, **kwargs)

        @staticmethod
        def zeros(shape, *, dtype=None, device=None):
            return torch.zeros(shape, dtype=dtype, device="cpu")

        @staticmethod
        def equal(a, b):
            return torch.equal(a, b)

    # Corrupt readback (all zeros instead of canary) -> MUST fail closed and still unregister!
    real_dlpack = ht.dlpack_tensor_from_ptr
    monkeypatch.setattr(
        ht, "dlpack_tensor_from_ptr",
        lambda *_a, **_kw: torch.zeros((1, 8), dtype=torch.bfloat16),
        raising=False,
    )
    ok, reason = ht._probe_mapped_host_memory("cuda", 0, fake_cudart, torch_module=_FakeTorch)
    assert ok is False
    assert "readback" in reason.lower() or "canary" in reason.lower() or "mismatch" in reason.lower()
    assert len(unregistered) == 1

    # Positive control: exact canary readback via real DLPack CPU view succeeds and unregisters cleanly.
    monkeypatch.setattr(
        ht, "dlpack_tensor_from_ptr",
        lambda data_ptr, shape, dtype, *, device_type, device_id, owner, torch_module=None:
            real_dlpack(data_ptr, shape, dtype, device_type=ht.DL_DEVICE_CPU, device_id=0,
                        owner=owner, torch_module=torch),
        raising=False,
    )
    ok_good, reason_good = ht._probe_mapped_host_memory("cuda", 0, fake_cudart, torch_module=_FakeTorch)
    assert ok_good is True, reason_good
    assert len(unregistered) == 2


def test_pinned_embedding_refuses_added_or_lora_vocab(monkeypatch):
    """P2: added/LoRA vocabularies (org_vocab_size != num_embeddings) must not be pinned."""
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    active, _target, _draft, VocabParallelEmbedding, _Head = _install_fake_vllm(
        monkeypatch, tie_word_embeddings=False, vocab_size=96, hidden_size=64, device="cuda:0",
    )
    discrete_topo = HostMemoryTopology(
        device="cuda:0", backend="cuda", is_integrated=False,
        can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
    )
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: discrete_topo)

    class Config:
        target_scheme = {}
        embed_placement = {}
        _tied_scheme = None

        def _module_lookup(self, prefix):
            return prefix, self.target_scheme, ()

        def embed_placement_for(self, prefix):
            return None

    active.quant_config = Config()
    assert pe._selected_pinned_target(
        "language_model.model.embed_tokens", 104, 64, 96, Config,
    ) == (None, None)

    vpe = VocabParallelEmbedding(104, 64, org_num_embeddings=96, prefix="language_model.model.embed_tokens")
    vpe.org_vocab_size = 96
    vpe.num_embeddings = 104
    vpe.embedding_dim = 64
    vpe.num_embeddings_padded = 128
    vpe.num_embeddings_per_partition = 128
    vpe.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=96)

    assert pe.should_use_pinned_embedding(active.quant_config, vpe, "language_model.model.embed_tokens") is False
    with pytest.raises(ValueError, match="added|LoRA|org_vocab_size"):
        pe.build_pinned_embedding_method(
            "language_model.model.embed_tokens", vpe, target_device=torch.device("cpu"),
        )


def test_cuda_live_topology_and_discrete_uva_graph_replay(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("live CUDA/ROCm topology check requires a GPU")

    from tessera.serving import pinned_embedding as pe
    from tessera.serving.host_topology import detect_host_topology, reset_topology_cache_for_tests

    reset_topology_cache_for_tests()
    topo = detect_host_topology(torch.device("cuda"))
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "is_integrated", 1):
        # On UMA (e.g. DGX Spark GB10 or Strix Halo), topology MUST fail closed and never spill!
        assert topo.is_integrated is True
        assert topo.discrete_mapped_host is False
        pytest.skip(f"UMA GPU ({props.name}): correctly stays VRAM-resident")

    assert topo.is_integrated is False
    assert topo.discrete_mapped_host is True, f"expected verified discrete mapped host: {topo.reason}"

    _install_fake_vllm(
        monkeypatch, tie_word_embeddings=False, vocab_size=128, hidden_size=256,
        device=torch.device("cuda"),
    )
    gen = torch.Generator().manual_seed(99)
    ref_cpu = torch.randn(128, 256, generator=gen, dtype=torch.float32).bfloat16()
    ref_gpu = ref_cpu.to("cuda:0")

    # Test BOTH v0.30+ loader (honors requires_device_loading=False -> 0 B peak & steady VRAM)
    # AND v0.28 loader (moves parameter to GPU before process_weights_after_loading -> 0 B steady VRAM).
    for loader_mode in ("v030_honors_flag", "v028_moves_weight"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        vram_before = torch.cuda.memory_allocated()

        layer = _make_vpe_layer(0, 0, 128, tp=1, vocab=128, hidden=256, padded=128)
        method = pe.build_pinned_embedding_method("language_model.model.embed_tokens", layer)
        assert method.requires_device_loading is False
        layer.quant_method = method
        method.create_weights(layer, 256, [128], 256, 128, torch.bfloat16, layer.weight_loader)
        layer.weight.weight_loader(layer.weight, ref_cpu)
        if loader_mode == "v028_moves_weight":
            layer.weight.data = layer.weight.data.to("cuda:0")
        method.process_weights_after_loading(layer)

        torch.cuda.synchronize()
        vram_after = torch.cuda.memory_allocated()
        vram_peak = torch.cuda.max_memory_allocated()
        assert vram_after == vram_before, (
            f"{loader_mode}: steady-state pinned embedding kept {vram_after - vram_before} B VRAM"
        )
        if loader_mode == "v030_honors_flag":
            # Only the 1-row self-check probe_id (8 B) + 1-row output (512 B) may touch VRAM;
            # full table (65536 B) MUST NEVER be allocated on GPU.
            assert vram_peak - vram_before < ref_cpu.numel() * ref_cpu.element_size()
        assert layer.pinned_gather.target_device == torch.device("cuda", 0)

        # Eager parity (M=1, M=2, prefill).
        for ids in (
            torch.tensor([5], device="cuda:0", dtype=torch.int32),
            torch.tensor([5, 127], device="cuda:0", dtype=torch.int32),
            torch.tensor([[0, 17, 63, 127], [1, 32, 99, 4]], device="cuda:0", dtype=torch.int64),
        ):
            assert torch.equal(layer(ids), ref_gpu[ids.long()])

        # CUDA-graph capture and replay parity (M=2 MTP decode shape, zero host sync).
        static_ids = torch.tensor([1, 2], device="cuda:0", dtype=torch.int32)
        _ = layer(static_ids)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = layer(static_ids)
        for pair in ([0, 127], [42, 7], [19, 19]):
            static_ids.copy_(torch.tensor(pair, device="cuda:0", dtype=torch.int32))
            graph.replay()
            assert torch.equal(static_out, ref_gpu[static_ids.long()])
        del graph, static_out, static_ids, layer, method


_DISCRETE = SimpleNamespace(
    device="cuda:0", backend="cuda", is_integrated=False,
    can_map_host_memory=True, discrete_mapped_host=True, reason="verified discrete GPU",
)


@pytest.mark.parametrize("org, tp, pad_to, expected", [
    (1000, 1, 64, [(0, 1000)]),
    (1000, 8, 64, [(0, 128), (128, 256), (256, 384), (384, 512), (512, 640), (640, 768), (768, 896), (896, 1000)]),
    (130, 8, 64, [(0, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 130), (130, 130), (130, 130)]),
    (96, 2, 64, [(0, 64), (64, 96)]),
])
def test_vocab_shard_reproduces_vllm_padded_vocabulary_ranges(org, tp, pad_to, expected):
    from tessera.serving.pinned_embedding import vocab_shard

    assert [vocab_shard(org, rank, tp, pad_to) for rank in range(tp)] == expected


def test_vocab_shard_refuses_a_padded_vocabulary_that_does_not_divide():
    from tessera.serving.pinned_embedding import vocab_shard

    with pytest.raises(ValueError, match="vocabulary of 64 rows padded to 64 cannot shard for rank 0 of 3"):
        vocab_shard(64, 0, 3)


def _gather_ids(vocab, device="cpu"):
    edges = sorted({0, 1, vocab - 1, *range(23, vocab, 24), *range(24, vocab, 24), *range(127, vocab, 128)})
    return torch.tensor(edges[: (len(edges) // 4) * 4], dtype=torch.int64, device=device).view(4, -1)


@pytest.mark.parametrize("vocab", [1000, 130])
def test_partitioned_host_gather_tp_1_2_4_8_matches_each_rank_and_sums_to_the_full_table(vocab):
    from tessera.serving.pinned_embedding import PartitionedHostGather, vocab_shard

    gen = torch.Generator().manual_seed(vocab)
    full = torch.randn(vocab, 64, generator=gen, dtype=torch.float32).bfloat16()
    ids = _gather_ids(vocab)
    for tp in (1, 2, 4, 8):
        total = torch.zeros(*ids.shape, 64, dtype=torch.bfloat16)
        for rank in range(tp):
            gather = PartitionedHostGather(full, tp_rank=rank, tp_size=tp, target_device="cpu", topology=_DISCRETE)
            start, stop = vocab_shard(vocab, rank, tp)
            expected = torch.zeros(*ids.shape, 64, dtype=torch.bfloat16)
            owned = (ids >= start) & (ids < stop)
            expected[owned] = full[ids[owned]]
            out = gather(ids)
            assert torch.equal(out, expected), (vocab, tp, rank)
            total += out
        assert torch.equal(total, full[ids]), (vocab, tp)


@pytest.mark.parametrize("bad", [-1, 130])
@pytest.mark.parametrize("tp, rank", [(1, 0), (8, 3), (8, 7)])
def test_partitioned_host_gather_refuses_ids_outside_the_global_vocabulary_on_every_rank(tp, rank, bad):
    from tessera.serving.pinned_embedding import PartitionedHostGather

    gather = PartitionedHostGather(torch.zeros(130, 8, dtype=torch.bfloat16), tp_rank=rank, tp_size=tp,
                                   target_device="cpu", topology=_DISCRETE)
    with pytest.raises(RuntimeError, match="embedding token ID outside vocabulary"):
        gather(torch.tensor([0, bad, 5], dtype=torch.int64))


def test_an_empty_rank_still_refuses_float_ids_and_zeroes_valid_ids_it_does_not_own():
    from tessera.serving.pinned_embedding import PartitionedHostGather

    gather = PartitionedHostGather(torch.ones(130, 8, dtype=torch.bfloat16), tp_rank=7, tp_size=8,
                                   target_device="cpu", topology=_DISCRETE)
    assert gather.start == gather.stop == 130
    with pytest.raises(ValueError, match="embedding token IDs require int32 or int64, got torch.float32"):
        gather(torch.tensor([0.0, 5.0]))
    assert torch.equal(gather(torch.tensor([0, 129])), torch.zeros(2, 8, dtype=torch.bfloat16))


@pytest.mark.parametrize("reason", [
    "unified memory GPU (is_integrated=1): host spill frees 0 B",
    "Apple Silicon MPS uses unified memory; host spill frees 0 B",
])
def test_partitioned_host_gather_is_refused_on_unified_memory(reason):
    from tessera.serving.pinned_embedding import PartitionedHostGather

    uma = SimpleNamespace(discrete_mapped_host=False, reason=reason)
    with pytest.raises(ValueError, match=re.escape(f"PartitionedHostGather requires a verified discrete GPU ({reason})")):
        PartitionedHostGather(torch.zeros(128, 8, dtype=torch.bfloat16), tp_rank=0, tp_size=1,
                              target_device="cpu", topology=uma)


def test_cuda_live_partitioned_host_gather_tp_1_2_4_bit_exact_and_graph_replay():
    if not torch.cuda.is_available():
        pytest.skip("live partitioned host gather requires a GPU")
    from tessera.serving.host_topology import detect_host_topology, reset_topology_cache_for_tests
    from tessera.serving.pinned_embedding import PartitionedHostGather

    reset_topology_cache_for_tests()
    topo = detect_host_topology(torch.device("cuda"))
    gen = torch.Generator().manual_seed(7)
    full = torch.randn(1000, 256, generator=gen, dtype=torch.float32).bfloat16()
    if getattr(torch.cuda.get_device_properties(0), "is_integrated", 1):
        assert not topo.discrete_mapped_host
        with pytest.raises(ValueError, match="requires a verified discrete GPU"):
            PartitionedHostGather(full, tp_rank=0, tp_size=1, target_device="cuda", topology=topo)
        pytest.skip(f"unified memory GPU: host gather refused ({topo.reason})")
    assert topo.discrete_mapped_host, f"expected verified discrete mapped host: {topo.reason}"
    ids = _gather_ids(1000, device="cuda")
    reference = full.to("cuda")[ids]
    for tp in (1, 2, 4):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        gathers = [PartitionedHostGather(full, tp_rank=r, tp_size=tp, target_device="cuda", topology=topo)
                   for r in range(tp)]
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before, "the host table must hold no device memory"
        assert torch.equal(sum(g(ids) for g in gathers), reference), tp
    static_ids = ids.clone()
    gathers[-1](static_ids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = gathers[-1](static_ids)
    for shift in (0, 250, 999):
        static_ids.copy_((ids + shift) % 1000)
        graph.replay()
        owned = (static_ids >= gathers[-1].start) & (static_ids < gathers[-1].stop)
        expected = torch.zeros_like(reference)
        expected[owned] = full.to("cuda")[static_ids[owned]]
        assert torch.equal(static_out, expected), shift


_DISCRETE_FIELDS = dict(device="cuda:0", backend="cuda", is_integrated=False, can_map_host_memory=True,
                 discrete_mapped_host=True, reason="verified discrete GPU")
_UMA_FIELDS = dict(device="cuda:0", backend="cuda", is_integrated=True, can_map_host_memory=None,
            discrete_mapped_host=False, reason="unified memory GPU (is_integrated=1)")


@pytest.mark.parametrize("rows", [96, 130, 1000, 151936])
def test_embed_host_resident_bytes_is_each_vllm_vocab_shard(rows):
    """tessera#3169: the pure-stdlib price is the rank cut both the export and the runtime use."""
    from tessera.resident_pricing import embed_host_resident_bytes
    from tessera.serving.pinned_embedding import vocab_shard
    from tessera.vocab_geometry import embedding_partition

    for tp in (1, 2, 4, 8):
        for element_bytes in (2, 4):
            priced = embed_host_resident_bytes(rows, 64, tp, elem_bytes=element_bytes)
            assert priced == [(stop - start) * 64 * element_bytes
                              for start, stop in (vocab_shard(rows, rank, tp) for rank in range(tp))]
            assert priced == [(stop - start) * 64 * element_bytes
                              for _width, start, stop in (embedding_partition(rows, tp, rank) for rank in range(tp))]
            assert sum(priced) == rows * 64 * element_bytes


def test_unified_memory_platforms_and_host_prices_refuse_what_they_cannot_name():
    from tessera.resident_pricing import embed_host_resident_bytes, is_unified_memory_platform

    for token in ("sm_121", "GB10", "gfx1151", "Strix_Halo", "M5", "m1", "apple-silicon", "apple_silicon",
                  "Metal", "mps"):
        assert is_unified_memory_platform(token), token
    for token in (None, "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120", "gfx1201", "gfx942"):
        assert not is_unified_memory_platform(token), token
    for bad in (121, b"sm_121", ["sm_121"], True):
        with pytest.raises(ValueError, match="platform"):
            is_unified_memory_platform(bad)
    for args, kwargs in (((0, 64, 1), {}), ((130, 0, 1), {}), ((130, 64, 0), {}), ((True, 64, 1), {}),
                         ((130.0, 64, 1), {}), ((130, 64, 5), {}), ((130, 64, 1), {"elem_bytes": 0})):
        with pytest.raises(ValueError):
            embed_host_resident_bytes(*args, **kwargs)


def _placement_config(monkeypatch, placement, *, arch="Qwen4MoeForConditionalGeneration"):
    """A real TesseraConfig over the fake vLLM, with ``placement`` as its embed_placement."""
    from tessera.serving import lane

    fake = _install_fake_vllm(monkeypatch, device="cuda:0", target_arch=arch)
    lane.reset_for_tests()
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    sys.modules.pop("tessera.serving.config", None)
    from tessera.serving.config import TesseraConfig

    owners = tuple(placement)
    config = TesseraConfig({}, owners, {"quant_method": "tessera", "config_groups": {}, "ignore": list(owners),
                                        "embed_placement": placement})
    fake[0].quant_config, fake[0].additional_config = config, {}
    return config, fake


def _vocab_layer(cls, prefix, *, rows=96, org=96, **kwargs):
    layer = cls(rows, 64, prefix=prefix, **kwargs)
    layer.org_vocab_size, layer.num_embeddings, layer.embedding_dim = org, rows, 64
    layer.num_embeddings_padded = layer.num_embeddings_per_partition = 128
    layer.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=org)
    return layer


def test_declared_host_pinned_serves_any_prefix_and_refuses_loudly_where_it_cannot(monkeypatch):
    """tessera#3169: a declared host_pinned module is served pinned, or refused by name; never VRAM."""
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    prefix = "custom_backbone.tok_embeddings"
    topology = [HostMemoryTopology(**_DISCRETE_FIELDS)]
    try:
        config, (active, target, draft, Vocab, Head) = _placement_config(monkeypatch, {prefix: "host_pinned"})
        monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: topology[0])
        assert config.embed_placement_for(prefix) == "host_pinned"
        assert config.embed_placement_for("language_model.model.embed_tokens") is None
        method = config.get_quant_method(_vocab_layer(Vocab, prefix), prefix)
        assert type(method).__name__ == "PinnedHostEmbeddingMethod"
        for needle, change in (
            ("requires a verified discrete GPU", lambda: topology.__setitem__(0, HostMemoryTopology(**_UMA_FIELDS))),
            ("untied", lambda: setattr(target.hf_text_config, "tie_word_embeddings", True)),
            ("MTP draft", lambda: setattr(active, "model_config", draft)),
        ):
            change()
            with pytest.raises(ValueError, match=needle):
                config.get_quant_method(_vocab_layer(Vocab, prefix), prefix)
        active.model_config = target
        target.hf_text_config.tie_word_embeddings = False
        topology[0] = HostMemoryTopology(**_DISCRETE_FIELDS)
        with pytest.raises(ValueError, match="only an input VocabParallelEmbedding"):
            config.get_quant_method(_vocab_layer(Head, prefix), prefix)
        with pytest.raises(ValueError, match="added or LoRA"):
            config.get_quant_method(_vocab_layer(Vocab, prefix, rows=104), prefix)

        # The constructor hook binds the declared prefix on UMA and tied too, so the builder refuses.
        topology[0] = HostMemoryTopology(**_UMA_FIELDS)
        target.hf_text_config.tie_word_embeddings = True
        pe.install(type(config))
        # An unnamed text vocabulary takes the one declared placement, once.
        assert Vocab(96, 64, prefix="").arguments[5:] == (config, prefix)
        assert Vocab(96, 64, prefix="").arguments[5:] == (None, "")
        assert Vocab(96, 64, prefix=prefix).arguments[5:] == (config, prefix)
        active.model_config = draft
        assert Vocab(96, 64, prefix=prefix).arguments[5:] == (None, prefix)
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_declared_device_placement_keeps_the_stock_embedding_on_a_discrete_gpu(monkeypatch):
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    prefix = "language_model.model.embed_tokens"
    try:
        for placement, served in (({}, "PinnedHostEmbeddingMethod"), ({prefix: "device"}, "NoneType")):
            config, (_active, _target, _draft, Vocab, _Head) = _placement_config(monkeypatch, placement)
            monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: HostMemoryTopology(**_DISCRETE_FIELDS))
            assert type(config.get_quant_method(_vocab_layer(Vocab, prefix), prefix)).__name__ == served
            pe.install(type(config))
            assert Vocab(96, 64, prefix=prefix).arguments[5] is (None if placement else config)
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


@pytest.mark.parametrize("placement", [["host_pinned"], {"x.embed": "vram"}, {"x.embed": None}, {"": "device"},
                                       {1: "device"}])
def test_tessera_config_refuses_an_invalid_embed_placement(monkeypatch, placement):
    from tessera.serving import lane

    _install_fake_vllm(monkeypatch)
    lane.reset_for_tests()
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    sys.modules.pop("tessera.serving.config", None)
    try:
        from tessera.serving.config import TesseraConfig

        with pytest.raises(ValueError, match="embed_placement"):
            TesseraConfig({}, (), {"embed_placement": placement})
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_embed_placement_follows_the_body_mapper(monkeypatch):
    from tessera.serving import lane
    from tessera.serving.weights_mapper import PrefixRename

    try:
        config, _fake = _placement_config(monkeypatch, {"custom_backbone.tok_embeddings": "host_pinned"},
                                          arch="Glm5NextForConditionalGeneration")
        config.apply_vllm_mapper(PrefixRename("custom_backbone.", "model.language_model."))
        assert config.embed_placement == {"model.language_model.tok_embeddings": "host_pinned"}
        assert config.embed_placement_for("model.language_model.tok_embeddings") == "host_pinned"
        assert config.embed_placement_for("custom_backbone.tok_embeddings") is None
        # vLLM pickles the quant config to its workers; the placement must survive the trip.
        assert pickle.loads(pickle.dumps(config)).embed_placement == config.embed_placement
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_storage_observation_finds_a_pinned_embedding_under_any_prefix(monkeypatch):
    from tessera.serving import pinned_embedding as pe
    from tessera.serving.endpoint_runtime import storage_observation
    from tessera.serving.host_topology import HostMemoryTopology

    _install_fake_vllm(monkeypatch, vocab_size=130, hidden_size=64, device="cpu")
    monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: HostMemoryTopology(**_DISCRETE_FIELDS))
    table = torch.randn(130, 64, generator=torch.Generator().manual_seed(3169)).bfloat16()

    def pinned(start, stop):
        layer = _make_vpe_layer(0, start, stop, vocab=130, hidden=64, padded=192, tp=2)
        method = layer.quant_method = pe.build_pinned_embedding_method(
            "custom_backbone.tok_embeddings", layer, target_device=torch.device("cpu"))
        method.create_weights(layer, 64, [96], 64, 192, torch.bfloat16, layer.weight_loader)
        layer.weight.weight_loader(layer.weight, table)
        method.process_weights_after_loading(layer)
        return layer

    model, backbone = torch.nn.Module(), torch.nn.Module()
    model.custom_backbone, backbone.tok_embeddings = backbone, pinned(96, 130)
    model.draft_alias = backbone.tok_embeddings
    observed = storage_observation(model)
    assert observed["unique_resident_bytes"] == 0
    record = observed["pinned_host_embedding"]
    assert record["owner_id"] == id(backbone.tok_embeddings) and record["vram_bytes"] == 0
    assert record["pinned_host_bytes"] == 34 * 64 * 2 and record["shape"] == [34, 64]
    model.second = pinned(0, 96)
    with pytest.raises(ValueError, match="2 pinned host embedding owners"):
        storage_observation(model)


class _WeightsMapper:
    """vLLM ``WeightsMapper`` order: each prefix rule, then each suffix rule; a None target drops the name."""

    def __init__(self, prefix=None, suffix=None):
        self.prefix, self.suffix = prefix or {}, suffix or {}

    def apply_list(self, names):
        out = []
        for name in names:
            for rules, matches in ((self.prefix, str.startswith), (self.suffix, str.endswith)):
                for old, new in rules.items():
                    if name is not None and matches(name, old):
                        name = None if new is None else (new + name[len(old):] if matches is str.startswith
                                                         else name[:len(name) - len(old)] + new)
            if name is not None:
                out.append(name)
        return out


#: DeepSeek V4.1 checkpoints name the input table ``embed.weight``; vLLM builds ``model.embed_tokens``.
_DSV41 = _WeightsMapper({"": "model."}, {".embed.weight": ".embed_tokens.weight"})


@pytest.mark.parametrize("placement, served", [("host_pinned", "PinnedHostEmbeddingMethod"), ("device", "NoneType")])
def test_a_dotless_placement_owner_takes_the_mappers_prefix_and_suffix_rules(monkeypatch, placement, served):
    """tessera#3169 R1: ``embed`` is mapped as ``embed.weight``, so the placement reaches ``model.embed_tokens``."""
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    topology = [HostMemoryTopology(**_DISCRETE_FIELDS)]
    try:
        config, (_active, _target, _draft, Vocab, _Head) = _placement_config(
            monkeypatch, {"embed": placement}, arch="DeepseekV4ForCausalLM")
        monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: topology[0])
        config.apply_vllm_mapper(_DSV41)
        assert config.embed_placement == {"model.embed_tokens": placement}
        assert config.ignore == ("model.embed_tokens",)
        layer = _vocab_layer(Vocab, "model.embed_tokens")
        assert type(config.get_quant_method(layer, "model.embed_tokens")).__name__ == served
        topology[0] = HostMemoryTopology(**_UMA_FIELDS)
        if placement == "host_pinned":
            with pytest.raises(ValueError, match="requires a verified discrete GPU"):
                config.get_quant_method(_vocab_layer(Vocab, "model.embed_tokens"), "model.embed_tokens")
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


@pytest.mark.parametrize("placement, mapper, needle", [
    ({"embed": "host_pinned"}, _WeightsMapper({"embed.weight": None}), r"embed\.weight to \[\]"),
    ({"embed": "device"}, _WeightsMapper({"": "model."}, {".embed.weight": ".embed_tokens.w"}), "embed_tokens.w'"),
    ({"embed": "host_pinned"}, _WeightsMapper({}, {"embed.weight": ".weight"}), r"to \['\.weight'\]"),
    ({"embed": "host_pinned", "tok": "device"},
     _WeightsMapper({"": "model."}, {".embed.weight": ".embed_tokens.weight", ".tok.weight": ".embed_tokens.weight"}),
     r"tok\.weight to \['model\.embed_tokens\.weight'\]"),
])
def test_a_placement_the_mapper_drops_malforms_or_merges_is_refused(monkeypatch, placement, mapper, needle):
    from tessera.serving import lane

    try:
        config, _fake = _placement_config(monkeypatch, placement, arch="DeepseekV4ForCausalLM")
        with pytest.raises(ValueError, match=needle):
            config.apply_vllm_mapper(mapper)
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_an_unnamed_constructor_that_passes_the_config_takes_the_declared_placement(monkeypatch):
    """tessera#3169 R1: ``VocabParallelEmbedding(rows, cols, quant_config=config)`` with no prefix."""
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    owner = "custom_backbone.tok_embeddings"
    try:
        for placement, fields, served in (("host_pinned", _DISCRETE_FIELDS, "PinnedHostEmbeddingMethod"),
                                          ("host_pinned", _UMA_FIELDS, "requires a verified discrete GPU"),
                                          ("device", _DISCRETE_FIELDS, "NoneType")):
            config, (active, _target, draft, Vocab, _Head) = _placement_config(monkeypatch, {owner: placement})
            topology = HostMemoryTopology(**fields)
            monkeypatch.setattr(pe, "detect_host_topology", lambda *a, topology=topology, **kw: topology)
            pe.install(type(config))
            layer = _vocab_layer(Vocab, "", quant_config=config)
            assert layer.arguments[5:] == (config, owner), placement
            # The real constructor now asks its config for this prefix.
            try:
                outcome = type(config.get_quant_method(layer, layer.arguments[6])).__name__
            except ValueError as exc:
                outcome = str(exc)
            assert served in outcome, (placement, fields["reason"], outcome)
            # Once claimed, and never inside an MTP draft's own construction.
            assert _vocab_layer(Vocab, "", quant_config=config).arguments[5:] == (config, "")
        config, (active, _target, draft, Vocab, _Head) = _placement_config(monkeypatch, {owner: "host_pinned"})
        pe.install(type(config))
        active.model_config = draft
        assert _vocab_layer(Vocab, "", quant_config=config).arguments[5:] == (config, "")
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()


def test_a_declared_host_pinned_table_stages_and_loads_only_bf16(monkeypatch):
    """tessera#3169 R1: it was priced as BF16, so a cast to another width is refused, not served."""
    from tessera.serving import lane, pinned_embedding as pe
    from tessera.serving.host_topology import HostMemoryTopology

    owner = "custom_backbone.tok_embeddings"
    try:
        config, (_active, _target, _draft, Vocab, _Head) = _placement_config(monkeypatch, {owner: "host_pinned"})
        monkeypatch.setattr(pe, "detect_host_topology", lambda *a, **kw: HostMemoryTopology(**_DISCRETE_FIELDS))
        layer = _vocab_layer(Vocab, owner)
        method = config.get_quant_method(layer, owner)
        loader = lambda param, loaded: param.data[:96].copy_(loaded)  # noqa: E731
        for dtype in (torch.float32, torch.float16):
            with pytest.raises(ValueError, match="declared host_pinned table is BF16"):
                method.create_weights(layer, 64, [128], 64, 128, dtype, loader)
        method.create_weights(layer, 64, [128], 64, 128, torch.bfloat16, loader)
        with pytest.raises(ValueError, match="loads BF16, got torch.float32"):
            layer.weight.weight_loader(layer.weight, torch.ones(96, 64, dtype=torch.float32))
        table = torch.randn(96, 64, generator=torch.Generator().manual_seed(3169)).bfloat16()
        layer.weight.weight_loader(layer.weight, table)
        assert torch.equal(layer.weight[:96], table)
    finally:
        sys.modules.pop("tessera.serving.config", None)
        lane.reset_for_tests()
