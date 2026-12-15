"""Exercise the tied LFM head constructor, wire load, and fixed-body export."""
import json
import sys
from types import SimpleNamespace

import pytest

from _serving_wire import inline_unit
import torch
from safetensors.torch import load_file, save_file

from export_moe_write_support import _cpu_trellis_memo
from _tied_vocab import CHOICES, CONFIG, CUDA_CONFIG, KEY, OWNER, SCALE, WIRE, cpu_repack, fp8_logits, source
from serving_dispatch_support import runtime_modules
from tessera import embedding_export, export_serving
from tessera.fused import parse_fused
from tessera.serving import lane
from tessera.unit_artifact import read_unit_artifact


@pytest.fixture(scope="module", autouse=True)
def _memoized_cpu_trellis():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(*_cpu_trellis_memo())
        yield


@pytest.fixture(scope="session", autouse=True)
def _register_cuda_fp4_op():
    """Register vLLM's scaled_fp4_quant before module-scoped runtime_modules stubs vllm."""
    from tessera.e4m3_operands import E2M1_MMA_PLATFORMS
    from tessera.serving.backend import probed_platform_token
    from tessera.serving.rdna_target import is_rdna_device
    from window_nvfp4_serving_support import _register_runtime_fp4_op

    vllm_stubbed = "vllm" in sys.modules and getattr(sys.modules["vllm"], "__file__", None) is None
    if (torch.cuda.is_available() and not is_rdna_device("cuda:0")
            and probed_platform_token(0, torch) in E2M1_MMA_PLATFORMS):
        _register_runtime_fp4_op()
    return vllm_stubbed


def export_checkpoint(tmp_path, monkeypatch, spec, platform, scale=1.0, weight_scale=1.0, options=(), config=None):
    """Export a source tied vocabulary for TP2 at ``platform``; return the source and output directories."""
    src, out = tmp_path / "source", tmp_path / "out"
    src.mkdir()
    weight = source(src, config or (CONFIG if platform.startswith("gfx") else CUDA_CONFIG))
    if weight_scale != 1.0:
        save_file({KEY: (weight.float() * weight_scale).bfloat16(), "model.norm.weight": weight[0].clone()},
                  src / "model.safetensors")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({KEY: spec}))
    args = ["export", str(src), str(out), "--device", "cpu", "--layers", "0", "--fit-tp-size", "2",
            "--allow-unserveable", "--target-platform", platform, "--plan-json", str(plan), *options]
    if spec["grid"] == "E2M1x2":
        scales = tmp_path / "scale.safetensors"
        save_file({OWNER + ".input_global_scale": torch.tensor(scale)}, scales)
        args.extend(["--input-scales", str(scales)])
    encode = embedding_export.encode_linear
    monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: encode(*a, **dict(kw, scale_refit=0)))
    monkeypatch.setattr(sys, "argv", args)
    export_serving.main()
    return src, out


@pytest.mark.parametrize("options", [
    ("--partition", "0/2", "--partition-runtime-image", "unused"),
    ("--cached-units", "unused/manifest.json"),
    ("--require-lane", "unused"),
])
def test_tied_vocab_refuses_split_and_cached_exports(tmp_path, monkeypatch, options):
    with pytest.raises(SystemExit, match=f"tied_vocab does not support .*{options[0]}"):
        export_checkpoint(tmp_path, monkeypatch, CHOICES[0], "gfx1201", options=options)
    assert not (tmp_path / "out").exists()


def test_tied_vocab_refuses_cached_expert_units(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="tied_vocab does not support .*--cached-expert-units"):
        export_checkpoint(tmp_path, monkeypatch, CHOICES[0], "gfx1201",
                          options=("--cached-expert-units", "unused/manifest.json"))
    assert not (tmp_path / "out").exists()


#: E4M3 MX tied vocabularies (#3147): one-term on CUDA and two-term on gfx1201, two blocks per row.
MX_TIED = [(dict(CHOICES[3], scale_group_k=128), "sm_121"), (dict(CHOICES[1], scale_group_k=128), "gfx1201")]


@pytest.fixture
def exported(tmp_path, monkeypatch, request):
    index, platform = request.param if isinstance(request.param, tuple) else (request.param, "gfx1201")
    if isinstance(index, dict):
        encode = export_serving.encode_linear_planes
        monkeypatch.setattr(export_serving, "encode_linear_planes", lambda *a, **kw: encode(*a, **kw, scale_refit=0))
        return export_checkpoint(tmp_path, monkeypatch, index, platform, config=CUDA_CONFIG)[1]
    src, out = export_checkpoint(tmp_path, monkeypatch, CHOICES[index % len(CHOICES)], platform)
    if index == len(CHOICES):
        from tessera.vocab_swap import swap_vocab
        swapped = tmp_path / "swapped"
        swap_vocab(out, src / "model.safetensors", swapped, CHOICES[1], device="cpu")
        return swapped
    return out


@pytest.mark.parametrize("exported", [(i, p) for p in ("gfx1201", "sm_121") for i in range(len(CHOICES) + 1)] + MX_TIED,
                         indirect=True)
def test_lfm_tie_and_load(exported, runtime_modules, monkeypatch):
    from vllm import config
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from tessera.serving.endpoint_runtime import storage_observation
    from tessera.serving.telemetry import observe_routes
    from tessera.serving.backend import probed_platform_token
    from tessera.serving.rdna_target import is_rdna_device
    from tessera.serving.storage import storage_identity
    from tessera.serving.tied_vocab import cuda_tied_pairs

    side = json.loads((exported / "config.json").read_text())["quantization_config"]
    payload = load_file(exported / "model.safetensors")
    manifest = json.loads((exported / "tessera_serving_manifest.json").read_text())
    cfg = json.loads((exported / "config.json").read_text())
    platform, cols = manifest["target_platform"], cfg["hidden_size"]
    for row in manifest["totals"]["per_rank"]["ranks"]:
        assert row["items"]["tied_vocab_bytes"] == manifest["modules"][OWNER]["resident_bytes_by_rank"][row["rank"]]
        assert row["items"]["dense_static_input_scale_bytes"] == 0
    expected_disk = sum(t.nbytes for k, t in payload.items() if k.startswith(OWNER + "."))
    assert manifest["modules"][OWNER]["checkpoint_tensor_bytes"] == expected_disk
    assert manifest["totals"]["on_disk_bytes"] == expected_disk + (exported / export_serving.SIDECAR_NAME).stat().st_size
    unit_blob = inline_unit(exported, parse_fused(payload[WIRE].numpy().tobytes())[0])
    decoded = read_unit_artifact(unit_blob)
    ref = decoded.bfloat16()
    if manifest["modules"][OWNER].get("plane") == "MX":
        from tessera.unit_artifact import parse_unit_artifact

        # A wrong block index must change some row: at least one row holds two exponents.
        plane = parse_unit_artifact(unit_blob).unit.scale_base.reshape(len(decoded), -1)
        assert plane.shape[1] > 1 and bool((plane.amax(1) > plane.amin(1)).any())
    hf = SimpleNamespace(**dict(CONFIG, hidden_size=cols))
    model = SimpleNamespace(hf_config=hf, hf_text_config=hf, model=str(exported))
    current = SimpleNamespace(model_config=model, parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: current)
    lane.reset_for_tests()
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    rdna = platform.startswith("gfx")
    live = torch.cuda.is_available() and (
        probed_platform_token(0, torch) == platform and (is_rdna_device("cuda:0") if rdna else True)
    )
    device = torch.device("cuda:0" if live else "cpu")
    if device.type == "cpu":
        from tessera.serving import telemetry

        cpu_repack(monkeypatch, platform)
        # lane.build_tessera_method latches the served platform; a CPU run has no device to probe.
        monkeypatch.setattr(telemetry, "_PLATFORM", platform)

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
        basis = (torch.eye(cols, dtype=torch.bfloat16, device=device) * magnitude)[::7]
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
                obj.embedding_dim = cols
                obj.tp_size, obj.tp_rank = tp, rank
                obj.shard_indices = SimpleNamespace(org_vocab_start_index=rank * width,
                                                    org_vocab_end_index=(rank + 1) * width)
            head.quant_method = dispatch.get_quant_method(head, "lm_head")
            for obj in (head, embed):
                obj.num_embeddings_per_partition = width
            head.quant_method.create_weights(head, cols, [width], cols, 128, torch.bfloat16, torch.Tensor.copy_)
            assert not list(head.parameters())
            embed.weight = torch.nn.Parameter(torch.empty(width, cols, dtype=torch.bfloat16, device=device))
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
            if tp == 1:
                blob = payload[WIRE].numpy().tobytes()
                wrong = bytearray(blob.replace(KEY.encode(), b"other.embed_tokens.weight", 1))
                wire.copy_(torch.frombuffer(wrong, dtype=torch.uint8))
                with pytest.raises(ValueError, match="unit_id"):
                    embed.quant_method.process_weights_after_loading(embed)
                wire.copy_(payload[WIRE])
            for _, obj in root.named_modules():
                if hasattr(obj, "quant_method"):
                    obj.quant_method.process_weights_after_loading(obj)
            assert not list(embed.parameters())
            assert storage_observation(root)["tied_vocab"]["retained_bf16_table_bytes"] == 0
            from tools.tessera_served_kl import audit_pricing, audit_routes

            spec = side["config_groups"]["tessera_model_embed_tokens"]["scheme"]
            module = manifest["modules"][OWNER]
            priced_bytes = module["resident_bytes_resident_mode"] if tp == 1 else module["resident_bytes_by_rank"][rank]
            rank_spec = dict(spec, resident_bytes_resident_mode=priced_bytes)
            audit_pricing({embed: (OWNER, rank_spec)}, priced_bytes)

            # Finding 1: both a retained full BF16 weight parameter and a 1-row BF16 view backed by
            # the full table must fail BOTH audit_pricing and storage_observation.
            full_bf16 = torch.empty(width, cols, dtype=torch.bfloat16, device=device)
            embed.register_parameter("weight", torch.nn.Parameter(full_bf16, requires_grad=False))
            try:
                with pytest.raises(ValueError):
                    audit_pricing({embed: (OWNER, rank_spec)}, priced_bytes)
                with pytest.raises(ValueError, match="retained"):
                    storage_observation(root)
            finally:
                del embed.weight
            embed.register_buffer("leaked_row", full_bf16[:1], persistent=False)
            try:
                with pytest.raises(ValueError):
                    audit_pricing({embed: (OWNER, rank_spec)}, priced_bytes)
                with pytest.raises(ValueError, match="retained"):
                    storage_observation(root)
            finally:
                del embed._buffers["leaked_row"]

            # Finding 4: empty apply must validate width & dtype (on both tied method and underlying
            # prepared dense op) and MUST NOT emit a served route event.
            for bad_empty in (
                torch.empty((0, cols - 16), dtype=torch.bfloat16, device=device),
                torch.empty((0, cols), dtype=torch.float32, device=device),
            ):
                with pytest.raises(ValueError):
                    embed.quant_method.apply(embed, bad_empty)
                with pytest.raises(ValueError):
                    embed.prepared.apply(bad_empty)
            with observe_routes() as empty_events:
                assert embed(ids[:0]).shape == (0, cols)
                assert embed.quant_method.apply(embed, ref[:0].to(device)).shape == (0, width)
            assert empty_events == []

            with observe_routes() as events:
                outputs.append(embed(ids))
                if device.type == "cuda":
                    projections.append(embed.quant_method.apply(embed, basis))
            routes = {"tied_vocab": dict(symbols=set(), decoders=set(), platforms=set(), states=set(), module_dispatches={})}
            def audit(records):
                audit_routes(records, {embed: (OWNER, spec)}, events[0][1]["platform"], routes)
            if not rdna:
                gather, projection = cuda_tied_pairs(
                    spec["native_library"], two_term=spec["activation_contract"] == "e4m3_per_row_unfloored_t2")
                assert (embed.prepared.gather_pair, embed.prepared.launch_pair) == (gather, projection)
            if device.type == "cpu":
                assert events[0][1]["platform"] == platform
            assert {e["kind"] for _, e in events} == (
                {"tied_vocab_gather", "tied_vocab_projection"} if device.type == "cuda" else {"tied_vocab_gather"})
            assert {(e["owner_id"], e["storage_id"]) for _, e in events} == {
                (id(embed), storage_identity(embed.prepared.named_tensors()))}
            for mutation, refusal in (({"storage_id": "wrong"}, "owner or storage mismatch"),
                                      ({"owner_id": 0}, "owner or storage mismatch"),
                                      ({"symbol": "fallback"}, "unexpected tied_vocab route")):
                with pytest.raises(ValueError, match=refusal):
                    audit([*events[:-1], (embed, dict(events[-1][1], **mutation))])
            if device.type == "cuda":
                audit(events)
            else:
                # Without a nonempty projection dispatch, audit_routes must refuse gather-only events.
                with pytest.raises(ValueError, match="missing tied_vocab gather or projection"):
                    audit(events)
            with pytest.raises(ValueError, match="token IDs"):
                embed(torch.tensor([0.5], device=device))
            if device.type == "cpu":
                with pytest.raises(RuntimeError, match="token ID"):
                    embed(torch.tensor([128]))
        assert torch.equal(sum(outputs).cpu(), ref[ids.cpu()])
        if projections:
            assert torch.equal(torch.cat(projections, dim=1).cpu().view(torch.int16), logits.view(torch.int16))
    lane.reset_for_tests()


@pytest.mark.parametrize("scale,weight_scale", [(1e-45, 1.0), (3e38, 1e-6)])
def test_cuda_w4a4_tied_vocab_refuses_an_unrepresentable_global_ratio(tmp_path, monkeypatch, scale, weight_scale):
    """The CUDA E2M1 role serves weight_global / input_global_scale as one FP32 ratio: overflow and
    underflow are refused where the bytes are written, as the independent head exporter does."""
    with pytest.raises(SystemExit, match="ratio"):
        export_checkpoint(tmp_path, monkeypatch, CHOICES[2], "sm_121", scale, weight_scale)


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
        cfg["quantization_config"].update(schema_minor=7, config_groups={}, ignore=[OWNER, "model.layers.0.self_attn.qkv_proj"])
    (exported / "config.json").write_text(json.dumps(cfg))
    manifest = json.loads((exported / "tessera_serving_manifest.json").read_text())
    manifest.update(modules={}, plan={KEY: "PASSTHROUGH"})
    manifest.pop("shared_alphabets", None)
    (exported / export_serving.SIDECAR_NAME).unlink(missing_ok=True)
    manifest["totals"]["passthrough_bytes"] = sum(t.nbytes for t in p.values())
    (exported / "tessera_serving_manifest.json").write_text(json.dumps(manifest))
    index_path = exported / "model.safetensors.index.json"
    if stock_body:
        index_path.unlink(missing_ok=True)
    else:
        index_path.write_text(json.dumps({"weight_map": dict.fromkeys(p, "model.safetensors")}))
    out = tmp_path / "swap"
    swap_vocab(exported, src / "model.safetensors", out, CHOICES[1], device="cpu")
    actual = load_file(out / "model.safetensors")
    assert set(actual) == {WIRE, "model.norm.weight", linear}
    assert torch.equal(actual[linear], p[linear])
    assert torch.equal(p["model.norm.weight"].view(torch.uint8), actual["model.norm.weight"].view(torch.uint8))
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(actual)
    assert index == dict(weight_map=dict.fromkeys(actual, "model.safetensors"),
                         metadata=dict(total_size=(out / "model.safetensors").stat().st_size))
    quant = json.loads((out / "config.json").read_text())["quantization_config"]
    assert quant["ignore"] == ["model.layers.0.self_attn.qkv_proj"]
    assert quant["schema_minor"] == 9 and quant["tp_agnostic"]
    assert (out / export_serving.SIDECAR_NAME).is_file()
    assert parse_fused(actual[WIRE].numpy().tobytes())[0].blob[10] == 9
    assert quant["quant_method"] != "tessera"


def test_tied_scheme_refuses_conflicting_bindings(runtime_modules, monkeypatch):
    from serving_dispatch_support import _config
    from tessera.serving.scheme import validate_tessera_scheme
    scheme = dict(structure="tied_vocab", family="TESSERA_BF16", grid="BF16", plane="CHANNEL",
                  body="WINDOW", rows=128, columns=64, q256=1024, wire_bytes=512,
                  roles=[["embed_tokens", 128]], activation_contract="bf16_unquantized")
    assert validate_tessera_scheme(scheme, OWNER)["structure"] == "tied_vocab"
    for invalid in ("row", "none", "columns", None):
        with pytest.raises(ValueError, match="tp_axis"):
            validate_tessera_scheme(dict(scheme, tp_axis=invalid), OWNER)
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


def test_default_fp8_tied_vocab_plan_matches_between_export_and_swap(tmp_path, monkeypatch):
    from tessera.vocab_swap import swap_vocab

    src, out = tmp_path / "source", tmp_path / "out"
    src.mkdir()
    source(src)
    spec = {"grid": "E4M3", "q256": 1024}  # omitted activation_contract
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({KEY: spec}))
    encode = embedding_export.encode_linear
    monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: encode(*a, **dict(kw, scale_refit=0)))
    monkeypatch.setattr(
        sys, "argv",
        ["export", str(src), str(out), "--device", "cpu", "--layers", "0",
         "--allow-unserveable", "--target-platform", "gfx1201", "--plan-json", str(plan)],
    )
    export_serving.main()
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    cfg = json.loads((out / "config.json").read_text())
    assert manifest["modules"][OWNER]["activation_contract"] == "e4m3_per_row_unfloored"
    assert cfg["quantization_config"]["config_groups"]["tessera_model_embed_tokens"]["scheme"]["activation_contract"] == "e4m3_per_row_unfloored"

    swapped = tmp_path / "swapped"
    swap_vocab(out, src / "model.safetensors", swapped, spec, device="cpu")
    swap_manifest = json.loads((swapped / "tessera_serving_manifest.json").read_text())
    swap_cfg = json.loads((swapped / "config.json").read_text())
    assert swap_manifest["modules"][OWNER]["activation_contract"] == "e4m3_per_row_unfloored"
    assert swap_cfg["quantization_config"]["config_groups"]["tessera_model_embed_tokens"]["scheme"]["activation_contract"] == "e4m3_per_row_unfloored"


@pytest.mark.parametrize("platform", ["gfx1201", "sm_121"])
def test_served_kl_score_accepts_tied_only_source_precision_body_and_rejects_retained_bf16(tmp_path, platform):
    import hashlib
    import math
    import numpy as np
    from tessera.rdna_regdirect_launch import RDNA_DENSE_BF16_PAIR, gather_pair
    from tessera.serving.storage import storage_identity
    from tessera.serving.tied_vocab import cuda_tied_pairs
    from tessera.serving.telemetry import emit_route
    from tools import served_kl as kl
    from tools.tessera_served_kl import score

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    gate = tmp_path / "gate.safetensors"
    save_file({"input_ids": torch.tensor([[0, 1, 0]])}, str(gate))
    teacher = np.log(np.array([[.75, .25], [.5, .5]]))
    npy = tmp_path / "w0.npy"
    np.save(npy, teacher)
    t_manifest = tmp_path / "teacher_logits.json"
    t_manifest.write_text(json.dumps({
        "model": "bf16-teacher", "model_dtype": "bfloat16", "vocab_size": 2,
        "model_sha256": "1" * 64, "gate_ids_sha256": digest(gate),
        "windows": [{"path": "w0.npy", "sha256": digest(npy), "byte_count": npy.stat().st_size,
                     "shape": [2, 2], "dtype": "float64"}],
    }))
    (tmp_path / "teacher_receipt.json").write_text(json.dumps({
        "model": "bf16-teacher", "model_sha256": "1" * 64, "engine": {"dtype": "bfloat16"},
        "teacher_logits_index_sha256": digest(t_manifest), "gate_ids_sha256": digest(gate),
    }))
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file({WIRE: torch.zeros(16, dtype=torch.uint8)}, ckpt / "model.safetensors")
    # CUDA reads the priced native_library from the checkpoint's scheme; the manifest does not carry it.
    scheme = {"structure": "tied_vocab", "grid": "BF16", "activation_contract": "bf16_unquantized",
              "native_library": "value"}
    groups = {"tessera_model_embed_tokens": {"format": "TESSERA", "targets": [OWNER], "scheme": scheme}}
    config = {"vocab_size": 2} if platform.startswith("gfx") else {
        "vocab_size": 2, "quantization_config": {"config_groups": groups}}
    (ckpt / "config.json").write_text(json.dumps(config))
    gather, projection = ((gather_pair("BF16"), RDNA_DENSE_BF16_PAIR) if platform.startswith("gfx")
                          else cuda_tied_pairs("value"))
    prepared_plane = torch.zeros(4, dtype=torch.int32)
    priced = prepared_plane.nbytes
    (ckpt / "tessera_serving_manifest.json").write_text(json.dumps({
        "modules": {OWNER: {"structure": "tied_vocab", "grid": "BF16",
                            "activation_contract": "bf16_unquantized",
                            "resident_bytes_resident_mode": priced}},
        "totals": {"resident_mode_bytes": priced},
    }))

    class TiedOnlyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            embed = torch.nn.Module()
            embed.prepared = SimpleNamespace(named_tensors=lambda: [("plane", prepared_plane)])
            embed.tied_storage_id = storage_identity([("plane", prepared_plane)])
            embed.quant_method = SimpleNamespace(resident_tensors=lambda m: [("plane", prepared_plane)])
            self.model.embed_tokens = embed
            self.lm_head = embed

        def forward(self, input_ids, positions):
            embed = self.model.embed_tokens
            emit_route(embed, kind="tied_vocab_gather", policy="TESSERA_BF16:resident",
                       contract="bf16_unquantized", symbol=gather[0],
                       decoder=gather[1], platform=platform, state="served",
                       prepared=embed.prepared)
            return positions[:, None]

        def compute_logits(self, hidden):
            embed = self.lm_head
            emit_route(embed, kind="tied_vocab_projection", policy="TESSERA_BF16:resident",
                       contract="bf16_unquantized", symbol=projection[0],
                       decoder=projection[1], platform=platform, state="served",
                       prepared=embed.prepared)
            table = torch.tensor([[.5, .5], [.25, .75], [.75, .25]], dtype=torch.float64).log()
            return table[hidden[:, 0]]

        def generate(self, prompts, params, use_tqdm):
            tokens = prompts[0]["prompt_token_ids"]
            self(input_ids=torch.tensor(tokens), positions=torch.arange(len(tokens)))
            sample = SimpleNamespace(token_ids=[0], logprobs=[{0: SimpleNamespace(logprob=math.log(.75))}])
            logps = [None, {1: SimpleNamespace(logprob=math.log(.5))}, {0: SimpleNamespace(logprob=math.log(.25))}]
            return [SimpleNamespace(outputs=[sample], prompt_logprobs=logps)]

    model = TiedOnlyModel()
    snapshot = kl.checkpoint_snapshot(ckpt)
    out = tmp_path / "receipt.json"
    args = SimpleNamespace(checkpoint=ckpt, gate_ids=gate, teacher_manifest=t_manifest,
                           gate_ids_sha256=digest(gate), max_windows=1, out=out,
                           mode="eager", platform=platform, tessera_commit="2" * 40)
    runtime = {"platform": platform}
    score(args, model, model, SimpleNamespace(prompt_logprobs=1), runtime, snapshot)
    receipt = json.loads(out.read_text())
    assert receipt["status"] == "pass"
    assert set(receipt["routes"]) == {"tied_vocab", "dispatch_count", "fallback_count"}
    assert receipt["routes"]["tied_vocab"]["symbols"] == sorted({gather[0], projection[0]})
    assert receipt["pricing_audit"]["total_served_bytes"] == priced

    # A CUDA scheme that prices no native_library cannot name the launches the serve must show.
    if not platform.startswith("gfx"):
        del scheme["native_library"]
        (ckpt / "config.json").write_text(json.dumps(config))
        args_unpriced = SimpleNamespace(**dict(vars(args), out=tmp_path / "receipt_unpriced.json"))
        with pytest.raises(ValueError, match="tied_vocab is priced for RDNA, but the platform is sm_121"):
            score(args_unpriced, model, model, SimpleNamespace(prompt_logprobs=1), runtime,
                  kl.checkpoint_snapshot(ckpt))
        assert not args_unpriced.out.exists()
        scheme["native_library"] = "value"
        (ckpt / "config.json").write_text(json.dumps(config))

    # Retained BF16 parameter or 1-row view on embed must be rejected inside score().
    bf16_table = torch.empty((128, 64), dtype=torch.bfloat16)
    model.model.embed_tokens.register_buffer("leaked_view", bf16_table[:1], persistent=False)
    args_leak = SimpleNamespace(**dict(vars(args), out=tmp_path / "receipt_leak.json"))
    with pytest.raises(ValueError, match="pricing model\\.embed_tokens"):
        score(args_leak, model, model, SimpleNamespace(prompt_logprobs=1), runtime, snapshot)
    assert not (tmp_path / "receipt_leak.json").exists()

    # Routed MoE layers retain fixed router state (e.g. LFM's 32-element FP32 e_score_correction_bias)
    # excluded from the compressed expert price; audit_pricing must accept that positive control.
    from tools.tessera_served_kl import audit_pricing

    experts = torch.nn.Module()
    experts.register_buffer("e_score_correction_bias", torch.zeros(32, dtype=torch.float32))
    experts.quant_method = SimpleNamespace(resident_tensors=lambda m: [("w", prepared_plane)])
    routed_spec = {"structure": "routed_moe", "resident_bytes_resident_mode": priced}
    assert audit_pricing({experts: ("experts", routed_spec)}, priced)["total_served_bytes"] == priced


def test_every_library_entry_the_tied_owners_call_is_registered():
    """The CPU tests stub the fused libraries, so only the source shows a missing pybind entry."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "tessera"
    called = set(re.findall(r"_ext\([^)]*\)\.(\w+)\(", (root / "serving" / "tied_vocab.py").read_text()))
    source = (root / "serving" / "csrc" / "routed_fused_window.cu").read_text()
    defined = set(re.findall(r'(?:m\.def\(|bind_(?:fp4|mx)\(m, )"(\w+)"', source))
    assert len(called) == 3 and called <= defined, sorted(called - defined)


def test_cuda_tied_vocab_plan_enforces_plugin_min_capability(tmp_path):
    source(tmp_path, CUDA_CONFIG)
    for platform in ("sm_80", "sm_86"):
        for choice in (CHOICES[0], CHOICES[1], CHOICES[3]):
            with pytest.raises(ValueError, match="sm_89"):
                embedding_export.plan_embedding(tmp_path, {"model.safetensors": [KEY]}, CUDA_CONFIG, choice, 1,
                                                platform=platform)
    for bad in ("sm_\uff18\uff19", "sm_abc", "sm_"):
        with pytest.raises(ValueError, match="platform token"):
            embedding_export.plan_embedding(tmp_path, {"model.safetensors": [KEY]}, CUDA_CONFIG, CHOICES[0], 1,
                                            platform=bad)


def test_fused_vocabulary_apply_normalizes_noncontiguous_and_negative_activations(monkeypatch):
    from tessera.serving import native_window, tied_vocab

    seen = []
    def record_dense(x, a_scale, *rest):
        assert x.is_contiguous() and not x.is_neg()
        seen.append(tuple(x.shape))
        return torch.zeros((x.shape[0], 4), dtype=torch.bfloat16)

    monkeypatch.setattr(native_window, "_fused_window_dense", record_dense)
    empty = torch.empty(0)
    role = SimpleNamespace(
        family="value", library="value", fp8=False, rows=4, cols=8, words=empty, table16=empty,
        init=empty, has_init=empty, wscale=empty, runs=empty, bdesc=empty, tile_words=1, slot_words=1,
    )
    owner = tied_vocab.FusedVocabulary(role, two_term=False)
    owner.apply(torch.eye(8, dtype=torch.bfloat16)[::2])
    owner.apply(torch.ones(2, 8, dtype=torch.bfloat16)._neg_view())
    assert seen == [(4, 8), (2, 8)]


def test_swap_shared_vocab_replaces_only_its_table(tmp_path, monkeypatch):
    from tessera.serving.tied_vocab import prepare_tied_vocab
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables
    from tessera.vocab_swap import swap_vocab

    src, out = export_checkpoint(tmp_path, monkeypatch, CHOICES[0], "sm_121", options=("--fit-tp-size", "1"))
    swapped = tmp_path / "swapped"
    swap_vocab(out, src / "model.safetensors", swapped, CHOICES[1], device="cpu")
    with pytest.raises(ValueError, match="tp_axis"):
        swap_vocab(out, src / "model.safetensors", tmp_path / "wrong", dict(CHOICES[1], tp_axis="row"), device="cpu")
    assert (out / SIDECAR_NAME).is_file()
    assert read_shared_tables(out / SIDECAR_NAME).keys().isdisjoint(read_shared_tables(swapped / SIDECAR_NAME))
    cpu_repack(monkeypatch, "sm_121")
    for path in (out, swapped):
        wire = load_file(path / "model.safetensors")[WIRE]
        member, = parse_fused(wire.numpy().tobytes())
        assert member.blob[10] == 9
        tables = read_shared_tables(path / SIDECAR_NAME)
        assert len(tables) == 1
        reference = read_unit_artifact(member.blob, shared_tables=tables).bfloat16()
        group, = json.loads((path / "config.json").read_text())["quantization_config"]["config_groups"].values()
        prepared = prepare_tied_vocab(wire.numpy().tobytes(), group["scheme"], (0, 128), wire.device, None,
                                      shared_tables=tables)
        assert torch.equal(prepared.gather(torch.arange(128)), reference)
        manifest = json.loads((path / "tessera_serving_manifest.json").read_text())
        assert group["scheme"]["tp_axis"] == manifest["modules"][OWNER]["tp_axis"] == "column"
        assert manifest["shared_alphabets"]["tables"] == {k: len(v) for k, v in tables.items()}
        assert manifest["totals"]["on_disk_bytes"] == wire.nbytes + (path / SIDECAR_NAME).stat().st_size
    (out / SIDECAR_NAME).unlink()
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    del manifest["shared_alphabets"]
    (out / "tessera_serving_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing"):
        swap_vocab(out, src / "model.safetensors", tmp_path / "bad", CHOICES[1], device="cpu")


def test_swap_vocab_accepts_default_cuda_export_without_target_platform(tmp_path, monkeypatch):
    from tessera.vocab_swap import swap_vocab

    src, out, swapped = tmp_path / "source", tmp_path / "out", tmp_path / "swapped"
    src.mkdir()
    source(src, CUDA_CONFIG)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({KEY: CHOICES[0]}))
    encode = embedding_export.encode_linear
    monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: encode(*a, **dict(kw, scale_refit=0)))
    monkeypatch.setattr(sys, "argv", [
        "export", str(src), str(out), "--device", "cpu", "--layers", "0", "--fit-tp-size", "2",
        "--allow-unserveable", "--plan-json", str(plan),
    ])
    export_serving.main()
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert "target_platform" not in manifest
    swap_vocab(out, src / "model.safetensors", swapped, CHOICES[1], device="cpu")
    swap_cfg = json.loads((swapped / "config.json").read_text())
    scheme = swap_cfg["quantization_config"]["config_groups"]["tessera_model_embed_tokens"]["scheme"]
    assert scheme["native_library"] == "e4m3mma"
    bad_manifest = dict(manifest, target_platform="sm_\uff18\uff19")
    (out / "tessera_serving_manifest.json").write_text(json.dumps(bad_manifest))
    with pytest.raises(ValueError, match="platform token"):
        swap_vocab(out, src / "model.safetensors", tmp_path / "swapped_bad", CHOICES[1], device="cpu")

    # The new vocabulary uses the same E4M3 table as the expert. The sidecar stays byte-identical.
    import hashlib

    from safetensors import safe_open
    from tessera.fused import pack_fused
    from tessera.shared_alphabet import SIDECAR_NAME, strip_shared_alphabet, write_shared_tables

    blob, key, table = strip_shared_alphabet(embedding_export.encode_linear(
        torch.randn(32, 32, generator=torch.Generator().manual_seed(0)), grid=export_serving.E4M3_GRID,
        q256=1024, scale_refit=0).blob)
    wire = torch.frombuffer(bytearray(pack_fused([("gate_proj", 32, blob)])), dtype=torch.uint8)
    with safe_open(str(out / "model.safetensors"), framework="pt") as body:
        metadata = body.metadata()
    save_file(dict(load_file(str(out / "model.safetensors")), **{"model.layers.0.mlp.experts.0.gate_proj.wire": wire}),
              str(out / "model.safetensors"), metadata=metadata)
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(
        load_file(str(out / "model.safetensors")), "model.safetensors")}))
    modules = dict(manifest["modules"], **{"model.layers.0.mlp.experts": {
        "structure": "routed_moe", "family": "TESSERA_FP8", "roles": [{
            "tensor": "model.layers.0.mlp.experts.0.gate_proj.weight", "rows": 32, "cols": 32}],
        "wire_bytes": len(wire), "container_bytes": len(wire), "resident_bytes_resident_mode": len(wire)}})

    def with_tables(tables):
        write_shared_tables(out / SIDECAR_NAME, tables)
        sidecar = (out / SIDECAR_NAME).read_bytes()
        (out / "tessera_serving_manifest.json").write_text(json.dumps(dict(manifest, modules=modules, shared_alphabets={
            "file": SIDECAR_NAME, "sha256": hashlib.sha256(sidecar).hexdigest(),
            "tables": {name: len(held) for name, held in sorted(tables.items())}})))
        return sidecar

    from tessera.shared_alphabet import checkpoint_tables, shared_tables_bytes
    original = dict(checkpoint_tables(out))
    with_tables({**original, key: table})
    sidecar = shared_tables_bytes({key: table})
    swap_vocab(out, src / "model.safetensors", tmp_path / "carried", CHOICES[1], device="cpu")
    assert (tmp_path / "carried" / SIDECAR_NAME).read_bytes() == sidecar
    totals = json.loads((tmp_path / "carried" / "tessera_serving_manifest.json").read_text())["totals"]
    assert totals["shared_alphabet_bytes"] == len(sidecar)
    assert totals["checkpoint_bytes"] == len(sidecar) + (tmp_path / "carried" / "model.safetensors").stat().st_size
    (out / SIDECAR_NAME).write_bytes(sidecar + b"\0")
    with pytest.raises(ValueError, match="is not the file .*shared_alphabets record names"):
        swap_vocab(out, src / "model.safetensors", tmp_path / "carried_bad", CHOICES[1], device="cpu")
    (out / SIDECAR_NAME).unlink()
    del manifest["shared_alphabets"]
    (out / "tessera_serving_manifest.json").write_text(json.dumps(dict(manifest, modules=modules)))
    with pytest.raises(ValueError, match=f"source: .* must hold exactly .*missing .*{key}"):
        swap_vocab(out, src / "model.safetensors", tmp_path / "carried_none", CHOICES[1], device="cpu")
    assert not (tmp_path / "carried_none").exists()
    with_tables({**original, key: table, hashlib.sha256(b"z").hexdigest(): b"z"})
    with pytest.raises(ValueError, match=r"source: .* must hold exactly .*missing \[\], unnamed \['"):
        swap_vocab(out, src / "model.safetensors", tmp_path / "carried_extra", CHOICES[1], device="cpu")


def test_cuda_fp4_registration_runs_before_vllm_stubs(_register_cuda_fp4_op, runtime_modules):
    assert _register_cuda_fp4_op is False
    assert "vllm" in sys.modules and getattr(sys.modules["vllm"], "__file__", None) is None


@pytest.mark.parametrize("platform,k", [("sm_90", 32), ("gfx1201", 128), ("sm_121", 32)])
def test_tied_vocab_refuses_invalid_mx_plan_before_encoding(tmp_path, monkeypatch, platform, k):
    spec = dict(CHOICES[3], scale_group_k=k)
    if platform == "sm_121":
        spec["activation_operators"] = dict.fromkeys((platform, "gfx1201"), spec.pop("activation_contract"))
    with pytest.raises(SystemExit, match=rf"{KEY}: MX scale_group_k .*got {k}"):
        export_checkpoint(tmp_path, monkeypatch, spec, platform)
    assert not (tmp_path / "out").exists()


def test_mx_tied_vocab_price(tmp_path, monkeypatch):
    encode = export_serving.encode_linear_planes
    monkeypatch.setattr(export_serving, "encode_linear_planes", lambda *a, **kw: encode(*a, **kw, scale_refit=0))
    records = []
    for width in (None, 128):
        root = tmp_path / str(width)
        root.mkdir()
        spec = CHOICES[3] if width is None else dict(CHOICES[3], scale_group_k=width)
        _, out = export_checkpoint(root, monkeypatch, spec, "sm_121")
        record = json.loads((out / "tessera_serving_manifest.json").read_text())["modules"][OWNER]
        records.append(record)
        side = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
        scheme, = [g["scheme"] for g in side.values() if OWNER in g["targets"]]
        assert scheme["plane"] == ("MX" if width else "CHANNEL")
        assert scheme.get("scale_group_k") == record["roles"][0].get("scale_group_k") == width
        member, = parse_fused(load_file(out / "model.safetensors")[WIRE].numpy().tobytes())
        meta = export_serving.parse_unit_metadata(inline_unit(out, member))
        assert meta.manifest.scale_plane.kind.name == scheme["plane"]
        if width:
            assert meta.manifest.geometry.group_weights == width
    channel, mx = records
    assert mx["resident_bytes_resident_mode"] == channel["resident_bytes_resident_mode"] - 128 * (4 - 2)
    assert mx["resident_bytes_by_rank"] == [b - 64 * (4 - 2) for b in channel["resident_bytes_by_rank"]]


def test_cuda_mx_gather_metadata():
    """The CUDA gather reads a UE8M0 [rows, K_blocks] plane on e4m3mma and refuses any other (#3147)."""
    from tessera.errors import GrammarError
    from tessera.routed_fused import TABLE_ENTRIES
    from tessera.serving.tied_vocab import _gather_columns

    rows, cols, tile = 64, 512, 4096
    ids = torch.tensor([0, 63])

    def columns(wscale, library="e4m3mma", table_dtype=torch.uint8):
        return _gather_columns(ids, torch.zeros(1, tile, dtype=torch.int32), torch.zeros(1, TABLE_ENTRIES, dtype=table_dtype),
                               torch.zeros(1, cols, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), wscale,
                               torch.zeros(1, 8, dtype=torch.int32), torch.zeros(1, cols // 32, 12, dtype=torch.int32),
                               rows, tile, library)

    assert columns(torch.ones(1, rows)) == (cols, None)
    for shift, k in enumerate((32, 64, 128, 256)):
        assert columns(torch.zeros(rows, cols // k, dtype=torch.uint8)) == (cols, shift)
    plane = torch.zeros(rows, 4, dtype=torch.uint8)
    with pytest.raises(ValueError, match="CUDA MX gather needs e4m3mma"):
        columns(plane, "e4m3", torch.int16)
    for bad in (plane[:-1], plane[:, :3].contiguous(), plane.reshape(1, -1), plane.T.contiguous()):
        with pytest.raises((ValueError, GrammarError)):
            columns(bad)
    with pytest.raises(GrammarError, match="scale_group_k"):
        columns(torch.zeros(rows, 1, dtype=torch.uint8))


def test_mx_tied_vocab_parses_at_the_probed_platform(tmp_path, monkeypatch):
    """A K32 MX tied vocabulary serves on Blackwell and refuses by width at parse on sm_90 (#3147)."""
    from tessera.serving.tied_vocab import prepare_tied_vocab
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables

    encode = export_serving.encode_linear_planes
    monkeypatch.setattr(export_serving, "encode_linear_planes", lambda *a, **kw: encode(*a, **kw, scale_refit=0))
    _, out = export_checkpoint(tmp_path, monkeypatch, dict(CHOICES[3], scale_group_k=32), "sm_121")
    side = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
    scheme, = [group["scheme"] for group in side.values() if OWNER in group["targets"]]
    blob = load_file(out / "model.safetensors")[WIRE].numpy().tobytes()
    tables = read_shared_tables(out / SIDECAR_NAME)
    for platform in ("sm_121", "sm_90"):
        with monkeypatch.context() as patch:
            cpu_repack(patch, platform)
            if platform == "sm_121":
                prepared = prepare_tied_vocab(blob, scheme, (0, 64), torch.device("cpu"), None, shared_tables=tables)
                assert prepared.role.mx_scale is not None
            else:
                with pytest.raises(ValueError, match=r"scale_group_k must be in \(128, 256\).*got 32"):
                    prepare_tied_vocab(blob, scheme, (0, 64), torch.device("cpu"), None, shared_tables=tables)


def test_swap_vocab_writes_the_mx_plane_it_is_asked_for(tmp_path, monkeypatch):
    """A vocabulary swap honours an E4M3 MX width as the exporter does, rather than writing CHANNEL (#3147)."""
    from tessera.serving.residency import resident_storage_bytes
    from tessera.serving.tied_vocab import prepare_tied_vocab
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables
    from tessera.vocab_swap import swap_vocab

    encode = export_serving.encode_linear_planes
    monkeypatch.setattr(export_serving, "encode_linear_planes", lambda *a, **kw: encode(*a, **kw, scale_refit=0))
    src, out = export_checkpoint(tmp_path, monkeypatch, CHOICES[0], "sm_121", options=("--fit-tp-size", "1"))
    swapped = tmp_path / "swapped"
    swap_vocab(out, src / "model.safetensors", swapped, dict(CHOICES[3], scale_group_k=128), device="cpu")
    group, = json.loads((swapped / "config.json").read_text())["quantization_config"]["config_groups"].values()
    record = json.loads((swapped / "tessera_serving_manifest.json").read_text())["modules"][OWNER]
    assert group["scheme"]["plane"] == record["plane"] == "MX"
    assert group["scheme"]["scale_group_k"] == record["roles"][0]["scale_group_k"] == 128
    wire = load_file(swapped / "model.safetensors")[WIRE]
    tables = read_shared_tables(swapped / SIDECAR_NAME)
    member, = parse_fused(wire.numpy().tobytes())
    cpu_repack(monkeypatch, "sm_121")
    prepared = prepare_tied_vocab(wire.numpy().tobytes(), group["scheme"], (0, 128), wire.device, None,
                                  shared_tables=tables)
    assert resident_storage_bytes(prepared.named_tensors()) == record["resident_bytes_resident_mode"]
    assert torch.equal(prepared.gather(torch.arange(128)),
                       read_unit_artifact(member.blob, shared_tables=tables).bfloat16())


def test_swap_vocab_refuses_cuda_mx_with_f16_library(tmp_path, monkeypatch):
    """CUDA E4M3 MX tied_vocab refuses TESSERA_FUSED_E4M3_MMA=f16 before publication (#3147)."""
    from tessera.routed_fused import ENV_E4M3_MMA
    from tessera.vocab_swap import swap_vocab

    encode = export_serving.encode_linear_planes
    monkeypatch.setattr(export_serving, "encode_linear_planes", lambda *a, **kw: encode(*a, **kw, scale_refit=0))
    src, out = export_checkpoint(tmp_path, monkeypatch, CHOICES[0], "sm_121", options=("--fit-tp-size", "1"))
    swapped = tmp_path / "swapped_f16"
    monkeypatch.setenv(ENV_E4M3_MMA, "f16")
    with pytest.raises(ValueError, match="CUDA E4M3 MX tied_vocab requires native_library 'e4m3mma'"):
        swap_vocab(out, src / "model.safetensors", swapped, dict(CHOICES[3], scale_group_k=128), device="cpu")
    assert not swapped.exists()


def test_tied_vocab_mx_refuses_gfx1151(tmp_path, monkeypatch):
    """gfx1151 has no E4M3 MX tier and refuses tied_vocab MX at planning and parse (#3147)."""
    from tessera.embedding_export import plan_embedding
    from tessera.serving.tied_vocab import prepare_tied_vocab
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables

    encode = export_serving.encode_linear_planes
    monkeypatch.setattr(export_serving, "encode_linear_planes", lambda *a, **kw: encode(*a, **kw, scale_refit=0))
    src, out = export_checkpoint(tmp_path, monkeypatch, dict(CHOICES[1], scale_group_k=128), "gfx1201",
                                 config=CUDA_CONFIG)
    with pytest.raises(ValueError, match="gfx1151"):
        plan_embedding(src, {"model.safetensors": [KEY]}, CUDA_CONFIG, dict(CHOICES[1], scale_group_k=128), 2,
                       platform="gfx1151")
    side = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
    scheme, = [group["scheme"] for group in side.values() if OWNER in group["targets"]]
    blob = load_file(out / "model.safetensors")[WIRE].numpy().tobytes()
    tables = read_shared_tables(out / SIDECAR_NAME)
    cpu_repack(monkeypatch, "gfx1151")
    with pytest.raises(ValueError, match="gfx1151"):
        prepare_tied_vocab(blob, scheme, (0, 64), torch.device("cpu"), None, shared_tables=tables)
