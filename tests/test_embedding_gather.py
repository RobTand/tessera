"""Read an explicitly exported vocabulary through the rank-local gather."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from serving_dispatch_support import TESSERA_MODE_ENV, runtime_modules
from tessera.serving import lane
from tessera import export_serving
from tessera.fused import parse_fused
from tessera.unit_artifact import read_unit_artifact

TARGET = "model.embed_tokens"
KEY = TARGET + ".weight"


def export_vocab(path, monkeypatch, plan, **fields):
    config = dict(architectures=["Qwen3ForCausalLM"], hidden_size=64, vocab_size=96,
                  tie_word_embeddings=False)
    config.update(fields)
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(1337)).bfloat16()
    src, out = path / "source", path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(config))
    save_file({KEY: weight, "lm_head.weight": weight.flip([0])}, src / "model.safetensors")
    sidecar = path / "plan.json"
    sidecar.write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--plan-json", str(sidecar),
                                     "--layers", "0", "--device", "cpu", "--fit-tp-size", "2"])
    export_serving.main()
    return out


@pytest.fixture
def resident_config(monkeypatch, runtime_modules):
    lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    yield runtime_modules
    lane.reset_for_tests()


@pytest.mark.parametrize(("grid", "q256"), [("E4M3", 960), ("BF16", 1792), ("E2M1x2", 896)])
def test_embedding_wire_gather(tmp_path, monkeypatch, grid, q256, resident_config):
    out = export_vocab(tmp_path, monkeypatch, {KEY: {"grid": grid, "q256": q256},
                                               "lm_head.weight": "PASSTHROUGH"})
    from tessera.serving.embedding import prepare_embedding
    payload = load_file(out / "model.safetensors")
    assert set(payload) == {TARGET + ".wire_bytes", "lm_head.weight"}
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    group, = config["config_groups"].values()
    scheme = group["scheme"]
    assert group["targets"] == [TARGET] and scheme["structure"] == "embedding_gather"
    blob = payload[TARGET + ".wire_bytes"].numpy().tobytes()
    member, = parse_fused(blob)
    reference = read_unit_artifact(member.blob).bfloat16()
    totals = json.loads((out / "tessera_serving_manifest.json").read_text())["totals"]
    assert len(blob) == scheme["wire_bytes"] == totals["on_disk_bytes"]
    for index, (start, stop) in enumerate(((0, 64), (64, 96), (0, 96))):
        shard = prepare_embedding(blob, scheme, TARGET, start, stop, "cpu", torch.bfloat16)
        actual = sum(t.untyped_storage().nbytes() for t in shard.buffers())
        price = (totals["per_rank"]["ranks"][index]["items"]["embedding_gather_bytes"]
                 if index < 2 else totals["resident_mode_bytes"])
        assert actual == price
        assert torch.equal(shard(torch.arange(stop - start)), reference[start:stop])
        assert all(t.shape != reference.shape for t in shard.buffers())
        ids = torch.tensor([[stop - start - 1, 0, 1], [1, 2, 0]], dtype=torch.int32)
        assert torch.equal(shard(ids), reference[ids.long() + start])
        assert shard(ids[:0]).shape == (0, 3, 64)
        for bad in (-1, stop - start):
            with pytest.raises((RuntimeError, ValueError), match="token"):
                shard(torch.tensor([bad]))
        if torch.cuda.is_available():
            shard.cuda()
            data = ids.cuda()
            eager = shard(data)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = shard(data)
            assert torch.equal(eager.cpu(), reference[ids.long() + start])
            data.copy_(ids.flip([1]))
            graph.replay()
            assert torch.equal(result.cpu(), reference[ids.flip([1]).long() + start])

    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm import distributed

    class Rank(torch.nn.Module, VocabParallelEmbedding):
        def __init__(self, start, stop):
            super().__init__()
            self.org_vocab_size = self.num_embeddings = 96
            self.num_embeddings_padded = 128
            self.num_embeddings_per_partition = self.embedding_dim = 64
            self.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=stop)

        def forward(self, input_):
            start = self.shard_indices.org_vocab_start_index
            stop = self.shard_indices.org_vocab_end_index
            local = (start <= input_) & (input_ < stop)
            ids = torch.where(local, input_ - start, 0)
            return self.quant_method.embedding(self, ids).masked_fill(~local[..., None], 0)

    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    dispatch = resident_config.from_config(config)
    with pytest.raises(ValueError, match="input VocabParallelEmbedding"):
        dispatch.get_quant_method(ParallelLMHead(), TARGET)
    ids = torch.tensor([95, 63, 0, 64, 64, 1])
    outputs = []
    for start, stop in ((0, 64), (64, 96)):
        rank = Rank(start, stop)
        method = rank.quant_method = dispatch.get_quant_method(rank, TARGET)
        method.create_weights(rank, 64, [64], 64, 128, torch.bfloat16, torch.Tensor.copy_)
        rank.wire_bytes.weight_loader(rank.wire_bytes, payload[TARGET + ".wire_bytes"])
        method.process_weights_after_loading(rank)
        assert not list(rank.parameters())
        outputs.append(rank(input_=ids))
        for invalid in (-1, 96, 127):
            with pytest.raises(RuntimeError, match="embedding token ID"):
                rank(torch.tensor([invalid]))
    assert torch.equal(sum(outputs), reference[ids])


@pytest.mark.parametrize(("fields", "reason"), [
    ({"tie_word_embeddings": True}, "tie_word_embeddings"),
    ({"vocab_size": 128}, "vocab_size"),
    ({"architectures": ["Glm5NextForConditionalGeneration"]}, "VocabParallelEmbedding"),
])
def test_refuse_embedding_before_write(tmp_path, monkeypatch, fields, reason):
    with pytest.raises(SystemExit, match=reason):
        export_vocab(tmp_path, monkeypatch, {KEY: {"grid": "E4M3", "q256": 1024}}, **fields)
    assert not (tmp_path / "out").exists()
    if fields.get("tie_word_embeddings"):
        control = tmp_path / "control"
        control.mkdir()
        out = export_vocab(control, monkeypatch, {KEY: "PASSTHROUGH"}, **fields)
        assert torch.equal(load_file(out / "model.safetensors")[KEY],
                           load_file(control / "source" / "model.safetensors")[KEY])
        assert "quantization_config" not in json.loads((out / "config.json").read_text())
