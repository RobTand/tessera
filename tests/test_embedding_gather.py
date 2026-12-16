"""Read an explicitly exported vocabulary through the rank-local gather."""
import hashlib
import json
from dataclasses import replace
from fractions import Fraction
import sys
from types import SimpleNamespace

import pytest

from _serving_wire import inline_unit, legacy_export
import torch
from safetensors.torch import load_file, save_file

from cpu_trellis_memo import _cpu_trellis_memo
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


@pytest.fixture(scope="module", autouse=True)
def _memoized_cpu_trellis():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(*_cpu_trellis_memo())
        yield


def export_vocab(path, monkeypatch, plan, *, options=(), head_rows=96, **fields):
    config = dict(architectures=["Qwen3ForCausalLM"], hidden_size=64, vocab_size=96,
                  tie_word_embeddings=False)
    config.update(fields)
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(1337)).bfloat16()
    src, out = path / "source", path / "out"
    src.mkdir(parents=True)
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
@pytest.mark.parametrize("minor", [7, 9])
def test_embedding_wire_gather(tmp_path, monkeypatch, grid, q256, resident_config, minor):
    from vllm import config as live
    from tessera.shared_alphabet import checkpoint_tables

    if minor == 7:
        legacy_export(monkeypatch)
    out = export_vocab(tmp_path, monkeypatch, {KEY: {"grid": grid, "q256": q256},
                                               "lm_head.weight": "PASSTHROUGH"})
    live.get_current_vllm_config_or_none().model_config.model = str(out)
    tables = checkpoint_tables(out)
    assert bool(tables) == (minor == 9)
    from tessera.serving.embedding import prepare_embedding
    payload = load_file(out / "model.safetensors")
    assert set(payload) == {TARGET + ".wire_bytes", "lm_head.weight"}
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    group, = config["config_groups"].values()
    scheme = group["scheme"]
    assert group["targets"] == [TARGET] and scheme["structure"] == "embedding_gather"
    blob = payload[TARGET + ".wire_bytes"].numpy().tobytes()
    member, = parse_fused(blob)
    assert member.blob[10] == config["schema_minor"] == minor
    reference = read_unit_artifact(member.blob, shared_tables=tables).bfloat16()
    totals = json.loads((out / "tessera_serving_manifest.json").read_text())["totals"]
    assert len(blob) == scheme["wire_bytes"] == totals["on_disk_bytes"] - totals.get("shared_alphabet_bytes", 0)
    for index, (start, stop) in enumerate(((0, 64), (64, 96), (0, 96))):
        shard = prepare_embedding(blob, scheme, TARGET, start, stop, "cpu", torch.bfloat16, shared_tables=tables)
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
        legacy_export(patch)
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
    ((), 32, "lm_head.weight"), (("--shared-candidate-pricing",), 96, "--shared-candidate-pricing"),
    (("--require-lane", "unused"), 96, "embedding_gather does not support --require-lane"),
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


QWEN4_TARGET = "model.language_model.embed_tokens"
QWEN4_KEY = QWEN4_TARGET + ".weight"
QWEN4_VLLM_TARGET = "language_model.model.embed_tokens"


def export_qwen4_vocab(path, monkeypatch, plan, *, options=(), head_rows=96, weight_key=QWEN4_KEY):
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 96,
            "hidden_size": 64,
            "tie_word_embeddings": False,
            "mtp_use_dedicated_embeddings": False,
        },
    }
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(2748)).bfloat16()
    src, out = path / "source", path / "out"
    src.mkdir(parents=True)
    (src / "config.json").write_text(json.dumps(config))
    save_file({weight_key: weight, "lm_head.weight": weight.flip([0])[:head_rows]},
              src / "model.safetensors")
    sidecar = path / "plan.json"
    sidecar.write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--plan-json", str(sidecar),
                                     "--layers", "0", "--device", "cpu", "--fit-tp-size", "2", *options])
    export_serving.main()
    return out


class _Qwen4Mapper:
    def apply_list(self, names):
        out = []
        for name in names:
            if name.startswith("model.language_model."):
                out.append("language_model.model." + name.removeprefix("model.language_model."))
            elif name.startswith("lm_head."):
                out.append("language_model." + name)
            else:
                out.append(name)
        return out


@pytest.mark.parametrize(("grid", "q256"), [("E4M3", 960), ("E2M1x2", 896)])
def test_qwen4_nested_embedding_export_mapper_and_shared_mtp_replay(
        tmp_path, monkeypatch, grid, q256, resident_config):
    from tessera.serving.embedding import prepare_embedding
    from tessera.serving.endpoint_runtime import storage_observation

    out = export_qwen4_vocab(
        tmp_path, monkeypatch,
        {QWEN4_KEY: {"grid": grid, "q256": q256}, "lm_head.weight": "PASSTHROUGH"},
    )
    payload = load_file(out / "model.safetensors")
    assert set(payload) == {QWEN4_TARGET + ".wire_bytes", "lm_head.weight"}
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    group, = config["config_groups"].values()
    scheme = group["scheme"]
    assert group["targets"] == [QWEN4_TARGET] and scheme["structure"] == "embedding_gather"

    blob = payload[QWEN4_TARGET + ".wire_bytes"].numpy().tobytes()
    member, = parse_fused(blob)
    from vllm import config as live
    from tessera.shared_alphabet import checkpoint_tables
    live.get_current_vllm_config_or_none().model_config.model = str(out)
    tables = checkpoint_tables(out)
    reference = read_unit_artifact(member.blob, shared_tables=tables).bfloat16()
    totals = json.loads((out / "tessera_serving_manifest.json").read_text())["totals"]
    shard = prepare_embedding(blob, scheme, QWEN4_VLLM_TARGET, 0, 96, "cpu", torch.bfloat16, shared_tables=tables)
    actual = sum(t.untyped_storage().nbytes() for t in shard.buffers())
    assert actual == totals["resident_mode_bytes"]

    if grid == "E2M1x2":
        assert hasattr(shard, "group_offsets")
        real_arange = torch.arange
        monkeypatch.setattr(torch, "arange", lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("E2M1x2 EmbeddingShard.forward must not allocate torch.arange per call")))
        try:
            for ids in (torch.tensor([7], dtype=torch.int32),
                        torch.tensor([7, 42], dtype=torch.int32),
                        torch.tensor([[0, 31, 95], [12, 64, 1]], dtype=torch.int64)):
                assert torch.equal(shard(ids), reference[ids.long()])
        finally:
            monkeypatch.setattr(torch, "arange", real_arange)

    dispatch = resident_config.from_config(config)
    dispatch.apply_vllm_mapper(_Qwen4Mapper())
    assert QWEN4_VLLM_TARGET in dispatch.target_scheme

    rank = make_rank(0, 0, 96, tp=1, padded=128)
    method = rank.quant_method = dispatch.get_quant_method(rank, QWEN4_VLLM_TARGET)
    method.create_weights(rank, 64, [128], 64, 128, torch.bfloat16, torch.Tensor.copy_)
    # Use the same-length runtime name to isolate the checkpoint owner check.
    wrong = bytearray(blob.replace(QWEN4_KEY.encode(), (QWEN4_VLLM_TARGET + ".weight").encode(), 1))
    rank.wire_bytes.weight_loader(rank.wire_bytes, torch.frombuffer(wrong, dtype=torch.uint8))
    with pytest.raises(ValueError, match="unit_id"):
        method.process_weights_after_loading(rank)
    rank.wire_bytes.weight_loader(rank.wire_bytes, payload[QWEN4_TARGET + ".wire_bytes"])
    method.process_weights_after_loading(rank)
    assert not list(rank.parameters()) and not hasattr(rank, "weight")

    # Shared target <-> Qwen4ExpMTP drafter module reference (M=1, M=2, prefill, empty).
    draft_model = SimpleNamespace(embed_tokens=rank)
    for ids in (
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([5, 95], dtype=torch.int32),
        torch.tensor([[0, 17, 63], [95, 32, 1]], dtype=torch.int64),
        torch.empty((0,), dtype=torch.int32),
    ):
        expected = reference[ids.long()]
        assert torch.equal(rank(ids), expected)
        assert torch.equal(draft_model.embed_tokens(ids), expected)

    model = torch.nn.Module()
    lm = torch.nn.Module()
    inner = torch.nn.Module()
    inner.embed_tokens = rank
    lm.model = inner
    lm.lm_head = torch.nn.Linear(64, 96, bias=False)
    model.language_model = lm
    obs = storage_observation(model)
    assert obs["unique_resident_bytes"] >= actual


def test_qwen4_wrong_or_duplicate_embedding_keys_refused_before_write(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="VocabParallelEmbedding"):
        export_qwen4_vocab(
            tmp_path / "flat_key", monkeypatch,
            {KEY: {"grid": "E4M3", "q256": 960}, "lm_head.weight": "PASSTHROUGH"},
            weight_key=KEY,
        )
    assert not (tmp_path / "flat_key" / "out").exists()

    with pytest.raises(SystemExit, match="multiple embedding"):
        export_qwen4_vocab(
            tmp_path / "dup_key", monkeypatch,
            {KEY: {"grid": "E4M3", "q256": 960},
             QWEN4_KEY: {"grid": "E4M3", "q256": 960},
             "lm_head.weight": "PASSTHROUGH"},
        )
    assert not (tmp_path / "dup_key" / "out").exists()


@pytest.mark.parametrize("call_style", ["keyword", "positional"])
def test_projection_routes_selectively_injects_vocab_parallel_embedding(monkeypatch, call_style):
    import types
    from tessera.serving import projection_routes

    class LinearBase:
        def __init__(self, input_size, output_size, bias=True, params_dtype=None,
                     quant_config=None, prefix=""):
            self.arguments = (input_size, output_size, bias, params_dtype, quant_config, prefix)

    class VocabParallelEmbedding:
        def __init__(self, num_embeddings, embedding_dim, params_dtype=None,
                     org_num_embeddings=None, padding_size=64, quant_config=None, prefix=""):
            self.arguments = (num_embeddings, embedding_dim, params_dtype,
                              org_num_embeddings, padding_size, quant_config, prefix)

    class ParallelLMHead(VocabParallelEmbedding):
        pass

    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers",
                 "vllm.model_executor.layers.linear",
                 "vllm.model_executor.layers.vocab_parallel_embedding"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["vllm.model_executor.layers.linear"].LinearBase = LinearBase
    vpe_mod = sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"]
    vpe_mod.VocabParallelEmbedding = VocabParallelEmbedding
    vpe_mod.ParallelLMHead = ParallelLMHead

    scheme = {"structure": "embedding_gather", "rows": 96, "columns": 64}

    class Config:
        def __init__(self, schemes):
            self.target_scheme = dict(schemes)

        def _module_lookup(self, prefix):
            return prefix, self.target_scheme, ()

    target_model_cfg = SimpleNamespace(name="target")
    draft_model_cfg = SimpleNamespace(name="draft")
    spec_cfg = SimpleNamespace(method="mtp", draft_model_config=draft_model_cfg)
    active = SimpleNamespace(quant_config=None, model_config=target_model_cfg, speculative_config=spec_cfg)
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(get_current_vllm_config_or_none=lambda: active))

    projection_routes.install(Config)
    wrapped = VocabParallelEmbedding.__init__
    projection_routes.install(Config)
    assert VocabParallelEmbedding.__init__ is wrapped

    def build_vpe(cls, rows, cols, *, quant_config=None, prefix=""):
        if call_style == "positional":
            return cls(rows, cols, torch.bfloat16, None, 64, quant_config, prefix)
        return cls(rows, cols, params_dtype=torch.bfloat16, quant_config=quant_config, prefix=prefix)

    # 1. Named prefix without quant_config -> injected.
    cfg_named = Config({QWEN4_VLLM_TARGET: scheme})
    active.quant_config = cfg_named
    layer = build_vpe(VocabParallelEmbedding, 96, 64, prefix=QWEN4_VLLM_TARGET)
    assert layer.arguments[5] is cfg_named and layer.arguments[6] == QWEN4_VLLM_TARGET

    # 2. Anonymous prefix="" matching (rows, cols) -> injected once (claim-once), second stays None.
    cfg_anon = Config({QWEN4_VLLM_TARGET: scheme})
    active.quant_config = cfg_anon
    first = build_vpe(VocabParallelEmbedding, 96, 64, prefix="")
    assert first.arguments[5] is cfg_anon and first.arguments[6] == QWEN4_VLLM_TARGET
    second = build_vpe(VocabParallelEmbedding, 96, 64, prefix="")
    assert second.arguments[5] is None and second.arguments[6] == ""

    # 3. Non-matching shape, ParallelLMHead, MTP draft, and non-embedding config -> never injected.
    cfg_guard = Config({QWEN4_VLLM_TARGET: scheme})
    active.quant_config = cfg_guard
    assert build_vpe(VocabParallelEmbedding, 128, 64, prefix="").arguments[5] is None
    assert build_vpe(ParallelLMHead, 96, 64, prefix="").arguments[5] is None
    assert build_vpe(ParallelLMHead, 96, 64, prefix=QWEN4_VLLM_TARGET).arguments[5] is None
    active.model_config = draft_model_cfg
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix=QWEN4_VLLM_TARGET).arguments[5] is None
    # Draft guard must also fire on MTP draft architecture even when model_config is a distinct copy.
    for draft_arch in ("Qwen4ExpMTP", "Glm5NextMTPModel"):
        active.model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[draft_arch]))
        assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None
        assert build_vpe(VocabParallelEmbedding, 96, 64, prefix=QWEN4_VLLM_TARGET).arguments[5] is None
    active.model_config = target_model_cfg
    active.quant_config = Config({"language_model.model.layers.0.self_attn.qkv_proj": {"structure": "dense"}})
    assert build_vpe(VocabParallelEmbedding, 96, 64, prefix="").arguments[5] is None

    # 4. tessera#3175: a constructor that passes its Tessera config with prefix="" takes the one
    # unclaimed embedding_gather target of its geometry, once, and never inside an MTP draft.
    cfg_given = Config({QWEN4_VLLM_TARGET: scheme})
    active.quant_config = cfg_given
    assert build_vpe(VocabParallelEmbedding, 96, 64, quant_config=cfg_given).arguments[5:] == (
        cfg_given, QWEN4_VLLM_TARGET)
    assert build_vpe(VocabParallelEmbedding, 96, 64, quant_config=cfg_given).arguments[5:] == (cfg_given, "")
    other = object()
    assert build_vpe(VocabParallelEmbedding, 96, 64, quant_config=other).arguments[5:] == (other, "")
    cfg_draft = Config({QWEN4_VLLM_TARGET: scheme})
    active.quant_config, active.model_config = cfg_draft, draft_model_cfg
    assert build_vpe(VocabParallelEmbedding, 96, 64, quant_config=cfg_draft).arguments[5:] == (cfg_draft, "")
    active.model_config = target_model_cfg


#: vLLM ``WeightsMapper`` rules for a dotless ``embed`` owner: the prefix rule maps the weight and the wire
#: alike; a suffix rule on ``.embed.weight`` maps the weight alone; the last two drop or malform it.
DOTLESS_MAPPERS = {
    "prefix": lambda name: "model.embed_tokens." + name.removeprefix("embed.") if name.startswith("embed.") else name,
    "weight_suffix": lambda name: ("model." + name).replace(".embed.weight", ".embed_tokens.weight"),
    "drop": lambda name: None if name == "embed.weight" else "model." + name,
    "malformed": lambda name: ("model." + name).replace(".embed.weight", ".embed_tokens.w"),
}


@pytest.mark.parametrize(("rule", "needle"), [
    ("prefix", None), ("weight_suffix", r"embed\.wire_bytes to \['model\.embed\.wire_bytes'\]"),
    ("drop", r"embed\.weight to \[\]"), ("malformed", r"embed_tokens\.w'"),
])
def test_a_dotless_embedding_gather_target_is_mapped_by_its_weight_and_its_wire(tmp_path, resident_config,
                                                                               paired_wire, rule, needle):
    """tessera#3175: ``embed`` is mapped as ``embed.weight``, and the loader must deliver ``embed.wire_bytes`` to
    the same module, so a prefix rule serves the gather end to end and a weight-only suffix rule (Codex R1
    P1), a dropped or a malformed weight is refused before a parameter exists. The wire's unit is
    ``embed.weight``, so its one ``embed_tokens`` role is read against the owner's own weight."""
    from tessera import embedding_export

    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(1337)).bfloat16()
    (tmp_path / "source").mkdir()
    save_file({KEY: weight, "lm_head.weight": weight.flip([0])}, tmp_path / "source" / "model.safetensors")
    fields = dict(architectures=["Qwen3ForCausalLM"], hidden_size=64, vocab_size=96, tie_word_embeddings=False)
    plan = embedding_export.plan_embedding(tmp_path / "source", {"model.safetensors": [KEY, "lm_head.weight"]},
                                           fields, {"grid": "E4M3", "q256": 960}, 2)
    wire, scheme, _record, _twin = embedding_export.encode_embedding(
        weight, replace(plan, weight_name="embed.weight", owner="embed"), verify=False, fit_tp=2, stock_twin=False)
    _, config = paired_wire
    config = json.loads(json.dumps(config))
    group, = config["config_groups"].values()
    group.update(targets=["embed"], scheme=scheme)
    dispatch = resident_config.from_config(config)

    class Mapper:  # one name in, at most one out; None drops it
        def apply_list(self, names):
            return [out for out in map(DOTLESS_MAPPERS[rule], names) if out is not None]

    if needle is not None:
        with pytest.raises(ValueError, match=needle):
            dispatch.apply_vllm_mapper(Mapper())
        return
    dispatch.apply_vllm_mapper(Mapper())
    assert set(dispatch.target_scheme) == {TARGET}
    rank = make_rank(0, 0, 64)
    method = rank.quant_method = dispatch.get_quant_method(rank, TARGET)
    method.create_weights(rank, 64, [64], 64, 128, torch.bfloat16, torch.Tensor.copy_)
    loaded, = Mapper().apply_list(["embed.wire_bytes"])  # the name the loader gives the checkpoint's wire
    assert loaded == TARGET + ".wire_bytes"
    rank.wire_bytes.weight_loader(rank.wire_bytes, wire)
    method.process_weights_after_loading(rank)
    member, = parse_fused(wire.numpy().tobytes())
    ids = torch.tensor([0, 5, 63, 64, 95])
    expected = read_unit_artifact(member.blob).bfloat16()[ids].masked_fill((ids >= 64)[:, None], 0)
    assert torch.equal(rank(input_=ids), expected)


@pytest.mark.parametrize("dedup_cache", [None, "--cached-expert-units", "--cached-units"])
def test_qwen4_embedding_gather_merges_with_cached_experts(tmp_path, monkeypatch, dedup_cache):
    from tessera import cached_unit, serving_parts

    src, cache = tmp_path / "source", tmp_path / "cache"
    src.mkdir()
    cache.mkdir()
    stack = "model.language_model.layers.1.mlp.experts"
    gen = torch.Generator().manual_seed(2811)
    dense = "model.language_model.layers.0.mlp.shared_expert.down_proj"
    width = 256 if dedup_cache else 128
    embedding = torch.randn(96, width, generator=gen).bfloat16()
    tensors = {
        QWEN4_KEY: embedding,
        "lm_head.weight": embedding.flip([0]),
        stack + ".gate_up_proj": torch.randn(2, 2 * width, width, generator=gen).bfloat16(),
        stack + ".down_proj": torch.randn(2, width, width, generator=gen).bfloat16(),
    }
    config = dict(architectures=["Qwen4MoeForConditionalGeneration"], tie_word_embeddings=False,
                  text_config=dict(hidden_size=width, vocab_size=96, num_experts=2,
                                   moe_intermediate_size=width, num_hidden_layers=2))
    spec = dict(grid="E2M1x2", q256=896) if dedup_cache else dict(grid="E4M3", q256=1024)
    plan = {stack: dict(spec, source_layout="out_first_chunked"), "lm_head.weight": "PASSTHROUGH",
            QWEN4_KEY: spec if dedup_cache else dict(grid="E4M3", q256=960)}
    complete = dedup_cache == "--cached-units"
    flags = []
    if dedup_cache:
        scales = {f"{stack}.{e}.{role}.input_global_scale": torch.tensor(2.)
                  for e in range(2) for role in ("gate_proj", "up_proj", "down_proj")}
        if complete:
            tensors[dense + ".weight"] = torch.randn(width, width, generator=gen).bfloat16()
            plan[dense + ".weight"] = spec
            scales[dense + ".input_global_scale"] = torch.tensor(2.)
            monkeypatch.setattr(export_serving, "output_partitions", lambda census, name: [width])
        save_file(scales, tmp_path / "scales.safetensors")
        flags = ["--input-scales", str(tmp_path / "scales.safetensors")]
    save_file(tensors, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(config))
    sidecar = tmp_path / "plan.json"
    sidecar.write_text(json.dumps(plan))

    def run_export(out, *options):
        monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--plan-json", str(sidecar),
                                         "--device", "cpu", "--fit-tp-size", "1", *flags, *map(str, options)])
        export_serving.main()

    embedding_export = sys.modules[export_serving.encode_embedding.__module__]
    encode_embedding = embedding_export.encode_linear
    monkeypatch.setattr(embedding_export, "encode_linear",
                        lambda *a, **kw: encode_embedding(*a, **dict(kw, scale_refit=0)))
    encode_expert = export_serving.encode_linear_planes
    baseline = tmp_path / "baseline"
    with monkeypatch.context() as patch:
        patch.setattr(export_serving, "encode_linear_planes",
                      lambda *a, **kw: encode_expert(*a, **dict(kw, scale_refit=0)))
        legacy_export(patch)
        run_export(baseline)

    payload = load_file(baseline / "model.safetensors")
    projection = export_serving.project_expert_plan(
        {name: list(weight.shape) for name, weight in tensors.items()}, config, {stack: plan[stack]})
    records = {}
    grid = export_serving.grid_for(spec["grid"])

    def cache_wire(wire, weight, name, unit=None):
        member, = parse_fused(payload[wire].numpy().tobytes())
        identity = export_serving.cached_input_identity(None, weight, name, unit, grid, spec["q256"])
        filename = f"unit-{len(records)}.wire"
        (cache / filename).write_bytes(member.blob)
        records[identity["unit"]] = cached_unit.make_unit_record(member.blob, identity, filename=filename)

    for unit in projection["stacks"][stack]["units"]:
        weight = export_serving.packed_expert_weight(tensors[unit["source_tensor"]], unit)
        cache_wire(unit["wire"], weight, unit["tensor"], unit)
    if complete:
        for target in (dense, QWEN4_TARGET):
            cache_wire(target + ".wire_bytes", tensors[target + ".weight"], target + ".weight")
        monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: pytest.fail("encoded embedding"))
        monkeypatch.setattr(export_serving, "encode_dense_role", lambda *a, **kw: pytest.fail("encoded dense"))
    cache_manifest = cache / "manifest.json"
    cache_manifest.write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA,
                                              source=serving_parts.source_identity(src), units=records)))
    monkeypatch.setattr(export_serving, "encode_linear_planes",
                        lambda *a, **kw: pytest.fail("cached export must not re-encode experts"))

    whole, merged = tmp_path / "whole", tmp_path / "merged"
    cached = ("--cached-expert-units", cache_manifest)
    if dedup_cache:
        cached = (dedup_cache, cache_manifest)
    run_export(whole, *cached)
    if dedup_cache:
        _check_repack(baseline, whole, payload, records)
    parts = [tmp_path / "part0", tmp_path / "part1"]
    for rank, part in enumerate(parts):
        run_export(part, *cached, "--partition", f"{rank}/2", "--partition-runtime-image",
                   "test/image@sha256:" + "a" * 64)
    serving_parts.merge_serving_parts(parts, merged, src)

    whole_config, merged_config = (json.loads((out / "config.json").read_text()) for out in (whole, merged))
    assert merged_config["quantization_config"]["ignore"] == whole_config["quantization_config"]["ignore"]
    assert merged_config == whole_config
    whole_modules, merged_modules = (json.loads((out / "tessera_serving_manifest.json").read_text())["modules"]
                                    for out in (whole, merged))
    assert whole_modules[QWEN4_TARGET]["structure"] == "embedding_gather"
    assert whole_modules[stack]["structure"] == "routed_moe"
    assert {role["cached_blob_sha256"] for role in whole_modules[stack]["roles"]} == {
        r["blob_sha256"] for name, r in records.items() if name.startswith(stack + ".")}
    assert merged_modules == whole_modules
    schemes = {g["targets"][0]: g["scheme"] for g in merged_config["quantization_config"]["config_groups"].values()}
    assert schemes[QWEN4_TARGET]["tp_axis"] == merged_modules[QWEN4_TARGET]["tp_axis"] == "column"
    for group, axis in (("w13", "column"), ("w2", "row")):
        assert schemes[stack]["groups"][group]["tp_axis"] == merged_modules[stack]["groups"][group]["tp_axis"] == axis
    if dedup_cache:
        _check_repack(baseline, merged, payload, records)
        (parts[0] / export_serving.SIDECAR_NAME).unlink()
        with pytest.raises(ValueError, match="shared_alphabets record"):
            serving_parts.validate_serving_part(parts[0], src, partition=(0, 2))


def _check_repack(baseline, out, old, records):
    from tessera.shared_alphabet import SIDECAR_NAME, hydrate_shared_alphabet, read_shared_tables
    from tessera.unit_codec import window_table_bytes

    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    original = json.loads((baseline / "tessera_serving_manifest.json").read_text())
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    schemes = {g["targets"][0]: g["scheme"] for g in config["config_groups"].values()}
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    shards = set(index.values())
    assert SIDECAR_NAME not in shards and config["schema_minor"] == 9
    new = {key: t for shard in shards for key, t in load_file(out / shard).items()}
    tables = read_shared_tables(out / SIDECAR_NAME)
    assert old.keys() == new.keys()
    assert all(torch.equal(old[k], new[k]) for k in old if not k.endswith((".wire", ".wire_bytes")))
    savings = {}
    for name, module in manifest["modules"].items():
        routed = module.get("structure") == "routed_moe"
        before = original["modules"][name]
        assert module["resident_bytes_resident_mode"] == before["resident_bytes_resident_mode"]
        assert module["wire_bytes"] == before["wire_bytes"]
        for role in module["roles"]:
            key = role["wire"] if routed else name + ".wire_bytes"
            one, = parse_fused(old[key].numpy().tobytes())
            two, = parse_fused(new[key].numpy().tobytes())
            assert (one.blob[10], two.blob[10]) == (7, 9), key
            assert hydrate_shared_alphabet(two.blob, tables, window_table_bytes) == one.blob
            assert torch.equal(read_unit_artifact(two.blob, shared_tables=tables), read_unit_artifact(one.blob))
            if (unit := role["tensor"].removesuffix(".weight")) in records:
                assert role["cached_blob_sha256"] == records[unit]["blob_sha256"] == hashlib.sha256(one.blob).hexdigest()
            assert role["blob_bytes"] == (new[key].nbytes if routed else len(two.blob))
            if not routed:
                assert schemes[name]["wire_bytes"] == module["container_bytes"] == new[key].nbytes
        savings[name] = before["container_bytes"] - module["container_bytes"]
    size = (out / SIDECAR_NAME).stat().st_size
    totals = manifest["totals"]
    assert totals["shared_alphabet_bytes"] == size
    assert totals["checkpoint_bytes"] == size + sum((out / f).stat().st_size for f in shards)
    disk = size + sum(t.nbytes for k, t in new.items() if k.endswith((".wire", ".wire_bytes")))
    assert totals["on_disk_bytes"] == disk
    assert totals["on_disk_bpp"] == disk * 8 / totals["quantized_params"]
    assert original["totals"]["on_disk_bytes"] - disk == sum(savings.values()) - size > 0
    print("Repack savings", savings, "sidecar", size, "net", sum(savings.values()) - size)


def test_qwen4_embedding_gather_with_cached_units_and_partition(tmp_path, monkeypatch):
    from tessera import cached_unit, serving_parts

    src = tmp_path / "source"
    src.mkdir()
    layer0 = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
    layer1 = "model.language_model.layers.1.mlp.shared_expert.down_proj.weight"
    gen = torch.Generator().manual_seed(2748)
    w_embed = torch.randn(96, 64, generator=gen).bfloat16()
    w_head = w_embed.flip([0]).contiguous()
    w0 = torch.randn(64, 64, generator=gen).bfloat16()
    w1 = torch.randn(64, 64, generator=gen).bfloat16()
    save_file(
        {QWEN4_KEY: w_embed, "lm_head.weight": w_head, layer0: w0, layer1: w1},
        src / "model.safetensors",
    )
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"hidden_size": 64, "vocab_size": 96, "tie_word_embeddings": False},
        "tie_word_embeddings": False,
    }
    (src / "config.json").write_text(json.dumps(config))

    plan = {
        layer0: {"grid": "E4M3", "q256": 960},
        layer1: {"grid": "E4M3", "q256": 960},
        QWEN4_KEY: {"grid": "E4M3", "q256": 960},
        "lm_head.weight": "PASSTHROUGH",
    }
    sidecar = tmp_path / "plan.json"
    sidecar.write_text(json.dumps(plan))

    def run_export(out, *extra):
        monkeypatch.setattr(export_serving, "output_partitions", lambda census, name: [64])
        monkeypatch.setattr(
            sys, "argv",
            ["export", str(src), str(out), "--plan-json", str(sidecar),
             "--device", "cpu", "--fit-tp-size", "2", *map(str, extra)],
        )
        export_serving.main()

    # 1. Fresh baseline export gives the exact reference wires and builds the dense cached-unit bundle.
    baseline = tmp_path / "baseline"
    run_export(baseline)
    base_payload = load_file(baseline / "model.safetensors")
    base_manifest = json.loads((baseline / "tessera_serving_manifest.json").read_text())
    assert QWEN4_TARGET + ".wire_bytes" in base_payload

    grid = export_serving.grid_for("E4M3")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    records = {}
    for idx, (name, weight) in enumerate(((layer0, w0), (layer1, w1))):
        module = name.removesuffix(".weight")
        member, = parse_fused(base_payload[module + ".wire_bytes"].numpy().tobytes())
        filename = f"unit-{idx}.wire"
        blob = inline_unit(baseline, member)
        (cache_dir / filename).write_bytes(blob)
        inputs = cached_unit.encoding_input_identity(weight, name, grid, 960, activation=None)
        records[module] = cached_unit.make_unit_record(blob, inputs, filename=filename)
    cache_manifest = cache_dir / "manifest.json"
    cache_manifest.write_text(json.dumps({
        "schema": cached_unit.CACHE_SCHEMA,
        "source": serving_parts.source_identity(src),
        "units": records,
    }))

    # Dense roles must be adopted from --cached-units without re-encoding; embed_tokens encodes fresh.
    monkeypatch.setattr(
        export_serving, "encode_dense_role",
        lambda *a, **kw: pytest.fail("cached export must not re-encode dense roles"),
    )

    # 2. Whole export with --cached-units emits model.language_model.embed_tokens.wire_bytes in one pass.
    cached_out = tmp_path / "cached_whole"
    run_export(cached_out, "--cached-units", cache_manifest)
    cached_payload = load_file(cached_out / "model.safetensors")
    assert set(cached_payload) == set(base_payload)
    assert torch.equal(cached_payload[QWEN4_TARGET + ".wire_bytes"], base_payload[QWEN4_TARGET + ".wire_bytes"])

    # 3. Partitioned export (0/2 and 1/2) WITH --cached-units + validate_serving_part + merge_serving_parts.
    image = "test/image@sha256:" + "a" * 64
    part0, part1 = tmp_path / "part0", tmp_path / "part1"
    run_export(part0, "--cached-units", cache_manifest, "--partition", "0/2", "--partition-runtime-image", image)
    run_export(part1, "--cached-units", cache_manifest, "--partition", "1/2", "--partition-runtime-image", image)
    serving_parts.validate_serving_part(part0, src, partition=(0, 2))
    serving_parts.validate_serving_part(part1, src, partition=(1, 2))

    merged = tmp_path / "merged"
    merged_manifest = serving_parts.merge_serving_parts([part0, part1], merged, src)
    index = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    embed_wire_key = QWEN4_TARGET + ".wire_bytes"
    assert embed_wire_key in index and QWEN4_KEY not in index
    merged_embed = load_file(merged / index[embed_wire_key])[embed_wire_key]
    assert torch.equal(merged_embed, base_payload[embed_wire_key])
    merged_qconfig = json.loads((merged / "config.json").read_text())["quantization_config"]
    embed_groups = [g for g in merged_qconfig["config_groups"].values() if QWEN4_TARGET in g["targets"]]
    assert len(embed_groups) == 1 and embed_groups[0]["scheme"]["structure"] == "embedding_gather"
    assert merged_manifest["totals"]["per_rank"]["ranks"] == base_manifest["totals"]["per_rank"]["ranks"]
    # The merged checkpoint says what the whole cached export says.
    whole_config = json.loads((cached_out / "config.json").read_text())
    assert json.loads((merged / "config.json").read_text()) == whole_config
    assert sorted(merged_qconfig["ignore"]) == sorted(whole_config["quantization_config"]["ignore"])
    whole_manifest = json.loads((cached_out / "tessera_serving_manifest.json").read_text())
    assert merged_manifest["modules"] == whole_manifest["modules"]

    # 4. Each part, checked alone or in the merge, is priced from its wire, and only the part
    # that wrote the embedding claims its bytes.
    owner, other = (part0, part1) if QWEN4_TARGET in json.loads(
        (part0 / "tessera_serving_manifest.json").read_text())["modules"] else (part1, part0)
    index_of = {part0: (0, 2), part1: (1, 2)}

    def forge(edits, match):
        originals = {part: (part / "tessera_serving_manifest.json").read_text() for part in (owner, other)}
        try:
            for part, edit in edits.items():
                document = json.loads(originals[part])
                edit(document)
                (part / "tessera_serving_manifest.json").write_text(json.dumps(document))
            for part in edits:
                with pytest.raises(ValueError, match=match):
                    serving_parts.validate_serving_part(part, src, partition=index_of[part])
            with pytest.raises(ValueError, match=match):
                serving_parts.merge_serving_parts([part0, part1], tmp_path / "forged", src)
            assert not (tmp_path / "forged").exists()
        finally:
            for part, text in originals.items():
                (part / "tessera_serving_manifest.json").write_text(text)

    def claims(document):
        return document["totals"]["per_rank"]["ranks"][0]["items"]

    def module(document):
        return document["modules"][QWEN4_TARGET]

    def overstate(document):  # module and claim agree with each other, not with the wire
        module(document)["resident_bytes_by_rank"][0] += 1
        claims(document)["embedding_gather_bytes"] += 1

    def move_claim(delta):
        return lambda document: claims(document).update(
            embedding_gather_bytes=claims(document).get("embedding_gather_bytes", 0) + delta)

    def field(name, value):
        return lambda document: module(document).update({name: value(module(document).get(name))})

    forge({owner: overstate}, "disagrees with the wire")
    forge({owner: move_claim(-8), other: move_claim(8)}, "per_rank embedding_gather_bytes")
    forge({other: lambda document: claims(document).update(tied_vocab_bytes=4)}, "per_rank tied_vocab_bytes")
    forge({owner: field("resident_bytes_resident_mode", lambda v: v + 1)}, "resident_bytes_resident_mode")
    forge({owner: field("container_bytes", lambda v: v + 1)}, "container_bytes")
    forge({owner: lambda document: claims(document).update(
        embedding_gather_bytes=float(claims(document)["embedding_gather_bytes"]))}, "per_rank embedding_gather_bytes")
    forge({other: lambda document: claims(document).update(embedding_gather_bytes=False)},
          "per_rank embedding_gather_bytes")
    forge({owner: lambda document: document["totals"].pop("per_rank")}, "must carry totals.per_rank")
    # The activation_contract check before the embedding proof already refuses this relabel.
    forge({owner: field("structure", lambda v: "tied_vocab")},
          "tied_vocab does not support --partition|activation_contract disagrees with manifest")
    for relabel in (field("structure", lambda v: "dense"), lambda document: module(document).pop("structure")):
        forge({owner: relabel}, "served only, and always, as structure embedding_gather")
