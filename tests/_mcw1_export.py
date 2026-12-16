"""Export an MCW1 input vocabulary, and build its vLLM ranks through ``TesseraConfig`` on stub vLLM modules."""
from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

TARGET = "model.embed_tokens"
KEY = TARGET + ".weight"
#: 130 rows pad to 192: TP2 holds 96 + 34 rows, TP4 48 + 48 + 34 + 0, TP8 six ranks of 24 or 10 rows and two empty.
ROWS, COLS = 130, 64


def export_mcw1(tmp_path, monkeypatch, entry, *options, fit_tp=4, out="out", cols=COLS, **config):
    """Export an untied 130-row BF16 vocabulary whose input table the plan sends to MCW1.

    The source is written once per ``tmp_path``. Returns ``(source, output, source weight)``."""
    from tessera import export_serving

    src = tmp_path / "source"
    weight = torch.randn(ROWS, cols, generator=torch.Generator().manual_seed(3175)).bfloat16()
    if not src.exists():
        src.mkdir(parents=True)
        fields = dict(architectures=["Qwen3ForCausalLM"], hidden_size=cols, vocab_size=ROWS,
                      tie_word_embeddings=False)
        (src / "config.json").write_text(json.dumps(dict(fields, **config)))
        save_file({KEY: weight, "lm_head.weight": weight.flip([0])}, src / "model.safetensors")
    (tmp_path / "plan.json").write_text(json.dumps({KEY: entry, "lm_head.weight": "PASSTHROUGH"}))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(tmp_path / out), "--plan-json",
                                     str(tmp_path / "plan.json"), "--layers", "0", "--device", "cpu",
                                     "--fit-tp-size", str(fit_tp), *map(str, options)])
    export_serving.main()
    return src, tmp_path / out, weight


def written_wire(out) -> torch.Tensor:
    """The ``<owner>.wire_bytes`` tensor as the export wrote it to its safetensors shard."""
    from safetensors import safe_open

    index = out / "model.safetensors.index.json"
    shard = json.loads(index.read_text())["weight_map"][TARGET + ".wire_bytes"] if index.exists() \
        else "model.safetensors"
    with safe_open(str(out / shard), framework="pt") as handle:
        return handle.get_tensor(TARGET + ".wire_bytes")


def unit_of(out) -> bytes:
    """The MCW1 unit inside the written wire's one ``embed_tokens`` member."""
    from tessera.fused import parse_fused

    member, = parse_fused(written_wire(out).numpy().tobytes())
    return bytes(member.blob)


def tessera_config(monkeypatch, tp):
    """``(TesseraConfig, VocabParallelEmbedding)`` imported over stub vLLM modules at TP world size ``tp``.

    ``monkeypatch`` restores every module, attribute and variable it replaces; the
    caller resets ``tessera.serving.lane``."""
    import tessera.serving as package
    from tessera.serving import lane

    def module(name, **attributes):
        value = types.ModuleType(name)
        vars(value).update(attributes)
        monkeypatch.setitem(sys.modules, name, value)

    hf = SimpleNamespace(tie_word_embeddings=False)
    live = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf, hf_text_config=hf))
    vocab = type("VocabParallelEmbedding", (), {})
    parameter = type("StubParameter", (torch.nn.Parameter,), {
        "__new__": lambda cls, data, **kwargs: torch.nn.Parameter.__new__(cls, data, requires_grad=False),
        "__init__": lambda self, data, **kwargs: None})
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.quantization"):
        module(name)
    module("vllm.config", get_current_vllm_config_or_none=lambda: live)
    module("vllm.distributed", get_tensor_model_parallel_world_size=lambda: tp)
    module("vllm.model_executor.layers.quantization.base_config",
           QuantizationConfig=type("QuantizationConfig", (), {}), QuantizeMethodBase=object)
    module("vllm.model_executor.layers.linear", LinearBase=type("LinearBase", (), {}),
           UnquantizedLinearMethod=type("UnquantizedLinearMethod", (), {}),
           LinearMethodBase=type("LinearMethodBase", (), {}), register_weight_loader_v2_supported_method=lambda c: c)
    module("vllm.model_executor.parameter", ModelWeightParameter=parameter, BasevLLMParameter=parameter,
           ChannelQuantScaleParameter=parameter, PerTensorScaleParameter=parameter)
    module("vllm.model_executor.layers.vocab_parallel_embedding", VocabParallelEmbedding=vocab,
           ParallelLMHead=type("ParallelLMHead", (vocab,), {}), UnquantizedEmbeddingMethod=type("UEM", (), {}))
    module("vllm.model_executor.layers.fused_moe", RoutedExperts=type("RoutedExperts", (), {}))
    monkeypatch.delitem(sys.modules, "tessera.serving.config", raising=False)
    monkeypatch.setattr(package, "config", None, raising=False)
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    lane.reset_for_tests()
    from tessera.serving.config import TesseraConfig

    return TesseraConfig, vocab


def vocab_rank(vocab, rank, tp):
    """One vLLM ``VocabParallelEmbedding`` rank of the 130-row table (padded to 192) and its padded width."""
    from tessera.vocab_geometry import embedding_partition

    width, start, stop = embedding_partition(ROWS, tp, rank)

    class Rank(torch.nn.Module, vocab):
        def __init__(self):
            super().__init__()
            self.org_vocab_size = self.num_embeddings = ROWS
            self.tp_size, self.tp_rank, self.embedding_dim = tp, rank, COLS
            self.num_embeddings_padded, self.num_embeddings_per_partition = width * tp, width
            self.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=stop)

        def forward(self, input_):  # vLLM's TP mask: a nonlocal ID reads local row 0 and is zeroed
            local = (start <= input_) & (input_ < stop)
            ids = torch.where(local, input_ - start, 0)
            return self.quant_method.embedding(self, ids).masked_fill(~local[..., None], 0)

    return Rank(), width
