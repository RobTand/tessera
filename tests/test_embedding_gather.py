"""Read an explicitly exported vocabulary through the rank-local gather."""
import hashlib
import json
from dataclasses import replace
from fractions import Fraction
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from serving_dispatch_support import TESSERA_MODE_ENV, runtime_modules
from tessera.serving import lane
from tessera import export_serving
from tessera.container import parse, plane_ranges, serialize
from tessera.errors import GrammarError
from tessera.fused import pack_fused, parse_fused
from tessera.planes import PlaneKind
from tessera.serving.endpoint_runtime import resident_bytes
from tessera.serving.scheme import validate_tessera_scheme
from tessera.unit_artifact import read_unit_artifact

TARGET = "model.embed_tokens"
KEY = TARGET + ".weight"


def export_vocab(path, monkeypatch, plan, *, options=(), head_rows=96, **fields):
    config = dict(architectures=["Qwen3ForCausalLM"], hidden_size=64, vocab_size=96,
                  tie_word_embeddings=False)
    config.update(fields)
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(1337)).bfloat16()
    src, out = path / "source", path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(config))
    save_file({KEY: weight, "lm_head.weight": weight.flip([0])[:head_rows]}, src / "model.safetensors")
    sidecar = path / "plan.json"
    sidecar.write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--plan-json", str(sidecar),
                                     "--layers", "0", "--device", "cpu", "--fit-tp-size", "2", *options])
    export_serving.main()
    return out


@pytest.fixture
def resident_config(monkeypatch, runtime_modules):
    lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    from vllm import config

    hf = SimpleNamespace(tie_word_embeddings=False)
    live = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf, hf_text_config=hf))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: live)
    yield runtime_modules
    lane.reset_for_tests()


def make_rank(rank, start, stop, *, tp=2, padded=128):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    class Rank(torch.nn.Module, VocabParallelEmbedding):
        def __init__(self):
            super().__init__()
            self.org_vocab_size = self.num_embeddings = 96
            self.tp_size, self.tp_rank = tp, rank
            self.num_embeddings_padded = padded
            self.num_embeddings_per_partition = padded // tp
            self.embedding_dim = 64
            self.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=stop)

        def forward(self, input_):
            start = self.shard_indices.org_vocab_start_index
            stop = self.shard_indices.org_vocab_end_index
            local = (start <= input_) & (input_ < stop)
            ids = torch.where(local, input_ - start, 0)
            return self.quant_method.embedding(self, ids).masked_fill(~local[..., None], 0)

    return Rank()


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
        logical = ids.long().unsqueeze(1)
        assert torch.equal(shard(torch._neg_view(-logical)), reference[logical + start])
        assert shard(ids[:0]).shape == (0, 3, 64)
        for bad in (-1, stop - start):
            with pytest.raises((RuntimeError, ValueError), match="token"):
                shard(torch.tensor([bad]))
        if torch.cuda.is_available():
            shard.cuda()
            data = ids.cuda()
            assert torch.equal(shard(torch._neg_view(-logical.cuda())).cpu(), reference[logical + start])
            eager = shard(data)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = shard(data)
            assert torch.equal(eager.cpu(), reference[ids.long() + start])
            data.copy_(ids.flip([1]))
            graph.replay()
            assert torch.equal(result.cpu(), reference[ids.flip([1]).long() + start])

    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm import distributed

    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    dispatch = resident_config.from_config(config)
    with pytest.raises(ValueError, match="input VocabParallelEmbedding"):
        dispatch.get_quant_method(ParallelLMHead(), TARGET)
    ids = torch.tensor([95, 63, 0, 64, 64, 1])
    outputs = []
    for index, (start, stop) in enumerate(((0, 64), (64, 96))):
        rank = make_rank(index, start, stop)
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

@pytest.fixture(scope="module")
def paired_wire(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        out = export_vocab(tmp_path_factory.mktemp("paired"), patch, {KEY: {"grid": "E2M1x2", "q256": 896}})
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    return load_file(out / "model.safetensors")[TARGET + ".wire_bytes"], config


def altered_plane(member, kind, missing, short_lut):
    """Rebuild the terminal, plane counts and digests for the altered packed bytes."""
    art = parse(member.blob)
    manifest = art.manifest
    planes, region = [], bytearray()
    for plane, offset, content, total in plane_ranges(manifest, art.terminal):
        raw = art.plane_region[offset:offset + total]
        if plane.kind == kind:
            count = plane.element_count - missing
            data = bytearray(raw[:(count * plane.element_bits + 7) // 8])
            data[-1] &= 255 << (-(count * plane.element_bits) % 8) & 255
            if short_lut:
                data[:] = bytes(len(data))
                data[-1] = 0x0f
            raw = bytes(data).ljust(plane.byte_length(count), b"\0")
            plane = replace(plane, counts=(*plane.counts[:-1], plane.counts[-1] - missing),
                            content_digest=hashlib.sha256(raw).digest())
        planes.append(plane)
        region.extend(raw)
    digest = hashlib.sha256(region).digest()
    record = replace(art.terminal, plane_elements=tuple(p.element_count for p in planes),
                     exact_bytes=len(region), exact_bpp=Fraction(8 * len(region), manifest.geometry.quantizable_params),
                     payload_digest=digest)
    scale = manifest.scale_plane
    if short_lut:
        scale = replace(scale, table=scale.table[:2])
    wire = serialize(replace(manifest, planes=tuple(planes), terminals=(record,), payload_digest=digest,
                             scale_plane=scale), bytes(region))
    return pack_fused([(member.name, member.rows, wire)])


@pytest.mark.parametrize(("kind", "missing", "short_lut"), [
    (PlaneKind.BODY, 1, False), (PlaneKind.BODY, 8, False),
    (PlaneKind.SCALE_REFINE, 1, False), (PlaneKind.SCALE_REFINE, 2, False), (PlaneKind.SCALE_REFINE, 0, True),
])
def test_invalid_packed_vocabulary(paired_wire, kind, missing, short_lut):
    from tessera.serving.embedding import prepare_embedding

    wire, config = paired_wire
    group, = config["config_groups"].values()
    blob = wire.numpy().tobytes()
    member, = parse_fused(blob)
    assert prepare_embedding(blob, group["scheme"], TARGET, 0, 1, "cpu", torch.bfloat16).rows == 1
    bad = altered_plane(member, kind, missing, short_lut)
    with pytest.raises((ValueError, GrammarError), match=kind.name):
        prepare_embedding(bad, dict(group["scheme"], wire_bytes=len(bad)), TARGET, 0, 1, "cpu", torch.bfloat16)


@pytest.mark.parametrize(("rows", "cols", "reason"), [(95, 64, "tuple"), (96, 63, "group")])
def test_sidecar_geometry(paired_wire, rows, cols, reason):
    _, config = paired_wire
    group, = config["config_groups"].values()
    assert validate_tessera_scheme(group["scheme"], TARGET)["rows"] == 96
    with pytest.raises(ValueError, match=reason):
        validate_tessera_scheme(dict(group["scheme"], rows=rows, columns=cols, roles=[["embed_tokens", rows]]), TARGET)


@pytest.mark.parametrize(("top", "text"), [(True, False), (False, True), (None, None)])
def test_live_tie_setting_precedes_allocation(monkeypatch, resident_config, paired_wire, top, text):
    from vllm import config as vllm_config

    _, config = paired_wire
    dispatch = resident_config.from_config(config)
    rank = make_rank(0, 0, 64)
    assert dispatch.get_quant_method(rank, TARGET)
    live = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(tie_word_embeddings=top),
                            hf_text_config=SimpleNamespace(tie_word_embeddings=text)))
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: live)
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        dispatch.get_quant_method(rank, TARGET)
    assert not list(rank.parameters())


def test_refuse_different_padding(resident_config, paired_wire):
    _, config = paired_wire
    rank = make_rank(0, 0, 96, padded=256)
    with pytest.raises(ValueError, match="padded"):
        resident_config.from_config(config).get_quant_method(rank, TARGET)
    assert not list(rank.parameters())


@pytest.mark.parametrize(("options", "head_rows", "reason"), [
    ((), 32, "lm_head.weight"), (("--shared-candidate-pricing",), 96, "--shared-candidate-pricing")
])
def test_export_refuses_incompatible_vocab(tmp_path, monkeypatch, options, head_rows, reason):
    with pytest.raises(SystemExit, match=reason):
        export_vocab(tmp_path, monkeypatch, {KEY: {"grid": "E2M1x2", "q256": 896}},
                     options=options, head_rows=head_rows)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("index", "start", "stop"), [(1, 32, 64), (3, 96, 96)])
def test_rank_receipt_and_method_replay(resident_config, paired_wire, index, start, stop):
    wire, config = paired_wire
    rank = make_rank(index, start, stop, tp=4)
    method = rank.quant_method = resident_config.from_config(config).get_quant_method(rank, TARGET)
    method.create_weights(rank, 64, [32], 64, 128, torch.bfloat16, torch.Tensor.copy_)
    rank.wire_bytes.weight_loader(rank.wire_bytes, wire)
    method.process_weights_after_loading(rank)
    model = torch.nn.Module()
    model.embed = rank
    model.head = torch.nn.Linear(64, 96, bias=False)
    facts = resident_bytes(model)
    named = {"resident:embed:" + k: t.untyped_storage().nbytes() for k, t in rank.gather.named_buffers()}
    assert {k: v["bytes"] for k, v in facts.items() if k.startswith("resident:")} == named
    assert bool(named) == (stop > start)
    member, = parse_fused(wire.numpy().tobytes())
    ref = read_unit_artifact(member.blob).bfloat16()
    def check_mask_input(module, args, kwargs):
        ids = args[0] if args else kwargs["input_"]
        assert not ids.is_neg(), "vLLM's compiled TP mask reads physical token IDs"

    rank.register_forward_pre_hook(check_mask_input, with_kwargs=True)
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        rank.to(device)
        source = torch.tensor([0, 32, 63, 41, 33, 64, 55, 95], device=device).reshape(2, 2, 2)
        backing = -source.transpose(0, 1).contiguous()
        ids = torch._neg_view(backing.transpose(0, 1))
        assert ids.is_neg() and not ids.is_contiguous()
        for data, known in ((ids, source), (ids[:, :0, :], source[:, :0, :])):
            def expected(logical):
                cpu = logical.cpu()
                return ref[cpu].masked_fill(~((cpu >= start) & (cpu < stop))[..., None], 0)
            assert torch.equal(rank(input_=data).cpu(), expected(known))
            if device == "cuda":
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = rank(data)
                backing.copy_(-source.flip([0]).transpose(0, 1))
                graph.replay()
                assert torch.equal(result.cpu(), expected(known.flip([0])))


@pytest.mark.parametrize("options", [
    ("--encode-dense-only",),
    ("--dense-cache", "unused/manifest.json"),
])
def test_dense_handoff_refuses_quantized_embedding(tmp_path, monkeypatch, options):
    with pytest.raises(SystemExit, match="embedding_gather.*dense handoff"):
        export_vocab(tmp_path, monkeypatch, {KEY: {"grid": "E4M3", "q256": 960},
                                             "lm_head.weight": "PASSTHROUGH"}, options=options)
    assert not (tmp_path / "out").exists()
