"""Exercise the tied LFM head constructor, wire load, and fixed-body export."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from _tied_vocab import CHOICES, CONFIG, KEY, OWNER, SCALE, WIRE, cpu_repack, fp8_logits, source
from serving_dispatch_support import runtime_modules
from tessera import embedding_export, export_serving
from tessera.fused import parse_fused
from tessera.serving import lane
from tessera.unit_artifact import read_unit_artifact


@pytest.fixture
def exported(tmp_path, monkeypatch, request):
    spec = CHOICES[request.param % len(CHOICES)]
    src, out = tmp_path / "source", tmp_path / "out"
    src.mkdir()
    source(src)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({KEY: spec}))
    args = ["export", str(src), str(out), "--device", "cpu", "--layers", "0",
            "--allow-unserveable", "--target-platform", "gfx1201", "--plan-json", str(plan)]
    if spec["grid"] == "E2M1x2":
        scale = tmp_path / "scale.safetensors"
        save_file({OWNER + ".input_global_scale": torch.tensor(1.)}, scale)
        args.extend(["--input-scales", str(scale)])
    encode = embedding_export.encode_linear
    monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: encode(*a, **dict(kw, scale_refit=0)))
    monkeypatch.setattr(sys, "argv", args)
    export_serving.main()
    if request.param == len(CHOICES):
        from tessera.vocab_swap import swap_vocab
        swapped = tmp_path / "swapped"
        swap_vocab(out, src / "model.safetensors", swapped, CHOICES[1], device="cpu")
        return swapped
    return out


@pytest.mark.parametrize("exported", range(len(CHOICES) + 1), indirect=True)
def test_lfm_tie_and_load(exported, runtime_modules, monkeypatch):
    from vllm import config
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from tessera.serving.endpoint_runtime import storage_observation
    from tessera.serving.telemetry import observe_routes
    from tessera.serving.rdna_target import is_rdna_device

    side = json.loads((exported / "config.json").read_text())["quantization_config"]
    payload = load_file(exported / "model.safetensors")
    manifest = json.loads((exported / "tessera_serving_manifest.json").read_text())
    expected_disk = sum(t.nbytes for k, t in payload.items() if k.startswith(OWNER + "."))
    assert manifest["modules"][OWNER]["checkpoint_tensor_bytes"] == expected_disk
    assert manifest["totals"]["on_disk_bytes"] == expected_disk
    unit_blob = parse_fused(payload[WIRE].numpy().tobytes())[0].blob
    decoded = read_unit_artifact(unit_blob)
    ref = decoded.bfloat16()
    hf = SimpleNamespace(**CONFIG)
    model = SimpleNamespace(hf_config=hf, hf_text_config=hf, model=str(exported))
    current = SimpleNamespace(model_config=model, parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: current)
    lane.reset_for_tests()
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    device = torch.device("cuda:0" if torch.cuda.is_available() and is_rdna_device("cuda:0") else "cpu")
    if device.type == "cpu":
        cpu_repack(monkeypatch)

    class Embed(torch.nn.Module, VocabParallelEmbedding):
        def forward(self, input_):
            lo = self.shard_indices.org_vocab_start_index
            mask = (input_ < lo) | (input_ >= lo + self.num_embeddings_per_partition)
            ids = (input_.long() - lo).masked_fill(mask, 0)
            return self.quant_method.embedding(self, ids).masked_fill(mask[..., None], 0)

    class Head(torch.nn.Module, ParallelLMHead):
        def tie_weights(self, embed):
            return self.quant_method.tie_weights(self, embed)

    ids = torch.tensor([0, 63, 64, 127, 64], device=device)
    if device.type == "cuda":
        operator = manifest["modules"][OWNER]["activation_contract"]
        magnitude = 2**-22 if operator == "e4m3_per_row_unfloored" else (6 if SCALE in payload else 1)
        basis = (torch.eye(64, dtype=torch.bfloat16, device=device) * magnitude)[::7]
        if operator.startswith("e4m3_"):
            basis[:, 1] = magnitude * 0.13
            logits = fp8_logits(unit_blob, basis, terms=2 if operator.endswith("_t2") else 1)
        else:
            logits = (basis.cpu().float() @ decoded.float().T).bfloat16()
    for tp in (1, 2):
        outputs, projections = [], []
        for rank in range(tp):
            dispatch = runtime_modules.from_config(side)
            root = torch.nn.Module()
            root.model = torch.nn.Module()
            embed = root.model.embed_tokens = Embed()
            head = Head()
            width = 128 // tp
            for obj in (head, embed):
                obj.num_embeddings = obj.org_vocab_size = obj.num_embeddings_padded = 128
                obj.embedding_dim = 64
                obj.tp_size, obj.tp_rank = tp, rank
                obj.shard_indices = SimpleNamespace(org_vocab_start_index=rank * width,
                                                    org_vocab_end_index=(rank + 1) * width)
            head.quant_method = dispatch.get_quant_method(head, "lm_head")
            for obj in (head, embed):
                obj.num_embeddings_per_partition = width
            head.quant_method.create_weights(head, 64, [width], 64, 128, torch.bfloat16, torch.Tensor.copy_)
            assert not list(head.parameters())
            embed.weight = torch.nn.Parameter(torch.empty(width, 64, dtype=torch.bfloat16, device=device))
            root.lm_head = head.tie_weights(embed)
            assert root.lm_head is embed and not hasattr(embed, "weight")
            with pytest.raises(ValueError, match="bound"):
                head.tie_weights(embed)
            with pytest.raises(ValueError, match="missing"):
                embed.quant_method.process_weights_after_loading(embed)
            wire = embed.wire_bytes
            with pytest.raises(ValueError, match="wire_bytes"):
                wire.weight_loader(wire, payload[WIRE].float())
            with pytest.raises(ValueError, match="wire_bytes"):
                wire.weight_loader(wire, payload[WIRE].reshape(1, -1))
            with pytest.raises(ValueError, match="wire_bytes"):
                wire.weight_loader(wire, payload[WIRE][:-1])
            if SCALE in payload:
                p = embed.trellis_input_global_scale
                for invalid in (0., -1., float("inf"), float("nan")):
                    with pytest.raises(ValueError, match="trellis_input_global_scale"):
                        p.weight_loader(p, torch.tensor(invalid))
            for name, p in embed.named_parameters():
                key = OWNER + "." + name
                p.weight_loader(p, payload[key])
                with pytest.raises(ValueError, match="duplicate"):
                    p.weight_loader(p, payload[key])
            for _, obj in root.named_modules():
                if hasattr(obj, "quant_method"):
                    obj.quant_method.process_weights_after_loading(obj)
            assert not list(embed.parameters())
            assert storage_observation(root)["tied_vocab"]["retained_bf16_table_bytes"] == 0
            with observe_routes() as events:
                outputs.append(embed(ids))
                assert embed(ids[:0]).shape == (0, 64)
                assert embed.quant_method.apply(embed, ref[:0].to(device)).shape == (0, width)
                if device.type == "cuda":
                    projections.append(embed.quant_method.apply(embed, basis))
            assert {event["kind"] for _, event in events} == {"tied_vocab_gather", "tied_vocab_projection"}
            from tools.tessera_served_kl import audit_routes
            spec = side["config_groups"]["tessera_model_embed_tokens"]["scheme"]
            routes = {"tied_vocab": dict(symbols=set(), decoders=set(), platforms=set(), states=set(), module_dispatches={})}
            def audit(records):
                audit_routes(records, {embed: (OWNER, spec)}, events[0][1]["platform"], routes)
            audit(events)
            for mutation in ({"storage_id": "wrong"}, {"owner_id": 0}, {"symbol": "fallback"}):
                with pytest.raises(ValueError):
                    audit([*events[:-1], (embed, dict(events[-1][1], **mutation))])
            assert len({(e["owner_id"], e["storage_id"]) for _, e in events}) == 1
            with pytest.raises(ValueError, match="token IDs"):
                embed(torch.tensor([0.5], device=device))
            if device.type == "cpu":
                with pytest.raises(RuntimeError, match="token ID"):
                    embed(torch.tensor([128]))
        assert torch.equal(sum(outputs).cpu(), ref[ids.cpu()])
        if projections:
            assert torch.equal(torch.cat(projections, dim=1).cpu().view(torch.int16), logits.view(torch.int16))
    lane.reset_for_tests()


@pytest.mark.parametrize("exported", [0], indirect=True)
@pytest.mark.parametrize("stock_body", [False, True])
def test_swap_preserves_body_and_index(exported, tmp_path, stock_body):
    from tessera.vocab_swap import swap_vocab
    src = tmp_path / "source"
    # The experiment starts with a BF16 passthrough table in a serving checkpoint.
    p = load_file(src / "model.safetensors")
    linear = "model.layers.0.self_attn.q_proj.weight"
    p[linear] = torch.eye(64, dtype=torch.bfloat16)
    save_file(p, exported / "model.safetensors")
    cfg = json.loads((exported / "config.json").read_text())
    if stock_body:
        del cfg["quantization_config"]
    else:
        cfg["quantization_config"].update(config_groups={}, ignore=[OWNER, "model.layers.0.self_attn.qkv_proj"])
    (exported / "config.json").write_text(json.dumps(cfg))
    manifest = json.loads((exported / "tessera_serving_manifest.json").read_text())
    manifest.update(modules={}, plan={KEY: "PASSTHROUGH"})
    manifest["totals"]["passthrough_bytes"] = sum(t.nbytes for t in p.values())
    (exported / "tessera_serving_manifest.json").write_text(json.dumps(manifest))
    (exported / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {key: "model.safetensors" for key in p}}))
    out = tmp_path / "swap"
    swap_vocab(exported, src / "model.safetensors", out, CHOICES[1], device="cpu")
    actual = load_file(out / "model.safetensors")
    assert set(actual) == {WIRE, "model.norm.weight", linear}
    assert torch.equal(actual[linear], p[linear])
    assert torch.equal(p["model.norm.weight"].view(torch.uint8), actual["model.norm.weight"].view(torch.uint8))
    assert set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]) == set(actual)
    quant = json.loads((out / "config.json").read_text())["quantization_config"]
    assert quant["ignore"] == ["model.layers.0.self_attn.qkv_proj"]
    assert quant["schema_minor"] > 0 and quant["tp_agnostic"]
    assert quant["quant_method"] != "tessera"


def test_tied_scheme_refuses_conflicting_bindings(runtime_modules, monkeypatch):
    from serving_dispatch_support import _config
    from tessera.serving.scheme import validate_tessera_scheme
    scheme = dict(structure="tied_vocab", family="TESSERA_BF16", grid="BF16", plane="CHANNEL",
                  body="WINDOW", rows=128, columns=64, q256=1024, wire_bytes=512,
                  roles=[["embed_tokens", 128]], activation_contract="bf16_unquantized")
    assert validate_tessera_scheme(scheme, OWNER)["structure"] == "tied_vocab"
    with pytest.raises(ValueError, match="model.embed_tokens"):
        validate_tessera_scheme(scheme, "lm_head")
    with pytest.raises(ValueError, match="embed_tokens"):
        validate_tessera_scheme(dict(scheme, roles=[["lm_head", 128]]), OWNER)
    for ignores, extra in (([OWNER], {}), ([], {"head": {"targets": ["lm_head"], "scheme": dict(scheme, structure="dense")}})):
        with pytest.raises(ValueError, match="ignored|lm_head"):
            runtime_modules.from_config(_config(scheme, [OWNER], ignores, extra))


def test_binding_refusals(tmp_path, monkeypatch, runtime_modules):
    from serving_dispatch_support import _config
    from vllm import config
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    scheme = dict(structure="tied_vocab", family="TESSERA_BF16", grid="BF16", plane="CHANNEL",
                  body="WINDOW", rows=128, columns=64, q256=1024, wire_bytes=8,
                  roles=[["embed_tokens", 128]], activation_contract="bf16_unquantized")
    lane.reset_for_tests()
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    dispatch = runtime_modules.from_config(_config(scheme, [OWNER]))
    top, nested = SimpleNamespace(**CONFIG), SimpleNamespace(**CONFIG)
    context = SimpleNamespace(model_config=SimpleNamespace(hf_config=top, hf_text_config=nested, model=str(tmp_path)),
                              parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: context)
    head = ParallelLMHead()
    save_file({WIRE: torch.zeros(8, dtype=torch.uint8)}, tmp_path / "model.safetensors")
    method = dispatch.get_quant_method(head, "lm_head")
    head.num_embeddings, head.org_vocab_size, head.num_embeddings_padded = 128, 128, 128
    head.embedding_dim, head.tp_size, head.tp_rank = 64, 1, 0
    head.num_embeddings_per_partition = 128
    head.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=128)
    for field in ("num_embeddings", "num_embeddings_padded", "num_embeddings_per_partition", "embedding_dim"):
        with monkeypatch.context() as patch:
            patch.setattr(head, field, 129)
            with pytest.raises(ValueError, match="partition"):
                method.create_weights(head, 64, [128], 64, 128, torch.bfloat16, None)
    with pytest.raises(ValueError, match="unbound"):
        dispatch.get_quant_method(head, OWNER)
    for target, field, value, error in ((top, "tie_word_embeddings", False, "tie_word_embeddings"),
                                       (top, "architectures", ["Qwen3ForCausalLM"], "Lfm2"),
                                       (context.parallel_config, "pipeline_parallel_size", 2, "pipeline_parallel_size")):
        with monkeypatch.context() as patch:
            patch.setattr(target, field, value)
            with pytest.raises(ValueError, match=error):
                dispatch.get_quant_method(head, "lm_head")
    for alias in ("lm_head.wire_bytes", "lm_head.weight", KEY):
        save_file({alias: torch.zeros(1)}, tmp_path / "second.safetensors")
        with pytest.raises(ValueError, match="vocabulary keys"):
            dispatch.get_quant_method(head, "lm_head")
    lane.reset_for_tests()
