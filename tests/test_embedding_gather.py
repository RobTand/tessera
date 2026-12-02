"""Read an explicitly exported vocabulary through the rank-local gather."""
import json
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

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


@pytest.mark.parametrize(("grid", "q256"), [("E4M3", 960), ("BF16", 1792), ("E2M1x2", 896)])
def test_embedding_wire_gather(tmp_path, monkeypatch, grid, q256):
    out = export_vocab(tmp_path, monkeypatch, {KEY: {"grid": grid, "q256": q256}})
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


@pytest.mark.parametrize(("fields", "reason"), [
    ({"tie_word_embeddings": True}, "tie_word_embeddings"),
    ({"vocab_size": 128}, "vocab_size"),
    ({"architectures": ["Glm5NextForConditionalGeneration"]}, "VocabParallelEmbedding"),
])
def test_refuse_embedding_before_write(tmp_path, monkeypatch, fields, reason):
    with pytest.raises(SystemExit, match=reason):
        export_vocab(tmp_path, monkeypatch, {KEY: {"grid": "E4M3", "q256": 1024}}, **fields)
    assert not (tmp_path / "out").exists()
