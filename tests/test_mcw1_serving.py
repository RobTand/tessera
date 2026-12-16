"""MCW1 v1.4 input embeddings: plan, price, export, adopt, prove and serve them (tessera#3175)."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from serving_dispatch_support import TESSERA_MODE_ENV, runtime_modules  # noqa: F401 -- module vLLM stubs
from tessera import export_serving
from tessera.serving import lane

TARGET = "model.embed_tokens"
KEY = TARGET + ".weight"
ROWS, COLS = 130, 64  # 130 rows pad to 192: TP2 holds 96 + 34 rows, TP4 48 + 48 + 34 + 0
UNIFORM = {"body": "MCW1", "kind": 1, "k": 3, "alpha": 0.25, "tp_axis": "column"}
TWO_BAND = {"body": "MCW1", "kind": 1, "k_hot": 7, "k_cold": 3, "split_row": 40, "target_bpw": 9.0}
CLIPPED = {"body": "MCW1", "kind": 0, "k_hot": 2, "k_cold": 6, "split_row": 110, "alpha": 0.75}


def export_mcw1(tmp_path, monkeypatch, entry, *options, fit_tp=4, out="out", cols=COLS, **config):
    """Export an untied 130-row BF16 vocabulary whose input table the plan sends to MCW1."""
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


def unit_of(out):
    from tessera.fused import parse_fused

    member, = parse_fused(load_file(out / "model.safetensors")[TARGET + ".wire_bytes"].numpy().tobytes())
    return member.blob


@pytest.fixture
def plugin(monkeypatch, runtime_modules):  # noqa: F811
    lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    from vllm import config, distributed

    hf = SimpleNamespace(tie_word_embeddings=False)
    live = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf, hf_text_config=hf))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: live)
    yield runtime_modules, monkeypatch, distributed
    lane.reset_for_tests()


def vocab_rank(rank, tp):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from tessera.vocab_geometry import embedding_partition

    width, start, stop = embedding_partition(ROWS, tp, rank)

    class Rank(torch.nn.Module, VocabParallelEmbedding):
        def __init__(self):
            super().__init__()
            self.org_vocab_size = self.num_embeddings = ROWS
            self.tp_size, self.tp_rank, self.embedding_dim = tp, rank, COLS
            self.num_embeddings_padded, self.num_embeddings_per_partition = width * tp, width
            self.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=stop)

        def forward(self, input_):
            local = (start <= input_) & (input_ < stop)
            ids = torch.where(local, input_ - start, 0)
            return self.quant_method.embedding(self, ids).masked_fill(~local[..., None], 0)

    return Rank(), width


# --------------------------------------------------------------------------------------------- pricing
def test_restated_mcw1_constants_and_rank_prices_equal_the_wires():
    """``resident_pricing`` and ``mcw1_plan`` restate the MCW1 constants and plane bytes so that neither
    imports the wire; each restatement equals ``mcw1_wire``'s over every rate, band split, kind and TP cut,
    and the restated band rules refuse what ``mcw1_header`` refuses."""
    from tessera import mcw1_plan, mcw1_wire, resident_pricing as pricing
    from tessera.errors import SchemaError

    assert (mcw1_plan.MCW1_MAGIC, mcw1_plan.MCW1_K_MIN, mcw1_plan.MCW1_K_MAX) == (
        mcw1_wire.MCW1_MAGIC, mcw1_wire.MCW1_K_MIN, mcw1_wire.MCW1_K_MAX)
    assert pricing.MCW1_MAX_CARRY_BYTES == 4 * mcw1_wire.MCW1_MAX_CARRY_WORDS
    for cols in (8, 64, 2048, 2056, 5120):
        assert pricing.mcw1_ntiles(cols) == mcw1_wire.mcw1_ntile(cols)
        assert [pricing.mcw1_row_stride_bytes(cols, k) for k in range(1, 9)] == [
            mcw1_wire.mcw1_row_stride(cols, k) for k in range(1, 9)]
    for rows, cols, tp in ((1, 8, 1), (130, 64, 2), (130, 2056, 4), (96, 256, 8), (300, 64, 5)):
        ranks = pricing.vocab_rank_rows(rows, tp)
        splits = sorted({1, rows // 3, rows - 1} - {0}) if rows > 1 else []
        for bands in [dict(k=k) for k in (1, 5, 8)] + [dict(k_hot=h, k_cold=c, split_row=split)
                                                      for split in splits for h, c in ((2, 7), (8, 1))]:
            split_row, k_hot, k_cold = (bands.get("split_row", 0), bands.get("k_hot", bands.get("k")),
                                        bands.get("k_cold", bands.get("k")))
            for kind in (0, 1):
                carry = [4 * (stop - start) * kind for start, stop in ranks]
                assert pricing.mcw1_rank_resident_bytes(
                    rows, cols, tp, kind=kind, **bands, carry_blob_bytes_by_rank=carry if kind else None) == [
                    mcw1_wire.mcw1_resident_bytes(stop - start, cols, kind, carry_payload_bytes=c,
                                                  **mcw1_wire.mcw1_slice_bands(split_row, k_hot, k_cold, start, stop))
                    if stop > start else 0 for (start, stop), c in zip(ranks, carry)], (rows, cols, tp, bands, kind)
    for bands in (dict(k=0), dict(k=9), dict(k=3, k_hot=4), dict(k_hot=3, k_cold=3, split_row=5),
                  dict(k_hot=2, k_cold=4, split_row=130), dict(k=3, k_hot=2, k_cold=4, split_row=5)):
        with pytest.raises(ValueError):
            pricing.mcw1_rank_resident_bytes(130, 64, 1, kind=0, **bands)
        with pytest.raises(SchemaError):
            mcw1_wire.mcw1_header(130, 64, 0, **bands)


def test_mcw1_rank_pricing_follows_the_wire_formula():
    """WIRE.md v1.4 planes by hand at TP 1, 2 and 4: one label guard per rank, a carry guard on each
    nonempty kind 1 rank, 0 B on an empty rank; the producer's vectors (PrismaQuant PR 6459)."""
    from tessera import mcw1_wire, resident_pricing as pricing

    assert (pricing.MCW1_TILE_WEIGHTS, pricing.MCW1_BLOCK_WEIGHTS, pricing.MCW1_GUARD_BYTES) == (
        mcw1_wire.MCW1_TILE_BLOCKS * mcw1_wire.MCW1_BLOCK_ELEMS, mcw1_wire.MCW1_BLOCK_ELEMS, mcw1_wire.MCW1_GUARD_BYTES)
    assert (pricing.MCW1_K_MIN, pricing.MCW1_K_MAX) == (mcw1_wire.MCW1_K_MIN, mcw1_wire.MCW1_K_MAX) == (1, 8)
    assert [pricing.mcw1_row_stride_bytes(256, k) for k in (3, 5, 7, 8)] == [48, 80, 112, 128]
    assert pricing.mcw1_row_stride_bytes(8, 1) == 4
    assert [pricing.mcw1_ntiles(c) for c in (8, 2048, 2056, 5120)] == [1, 1, 2, 3]
    rank = pricing.mcw1_rank_resident_bytes
    assert rank(96, 256, 4, kind=1, k=7, carry_blob_bytes_by_rank=[64, 0, 8, 0]) == [3876, 3812, 3820, 0]
    assert rank(96, 256, 1, kind=1, k=7, carry_blob_bytes_by_rank=[72]) == [11436]
    assert rank(96, 256, 2, kind=0, k=5) == [5264, 2640] and rank(96, 256, 1, kind=0, k=5) == [7888]
    assert rank(96, 256, 2, kind=0, k_hot=5, k_cold=5, split_row=0) == [5264, 2640]
    assert rank(96, 256, 2, kind=1, k_hot=8, k_cold=3, split_row=40, carry_blob_bytes_by_rank=[4, 12]) == [6696, 1776]
    assert rank(96, 256, 1, kind=1, k_hot=8, k_cold=3, split_row=40, carry_blob_bytes_by_rank=[16]) == [8436]
    for carry in ([2, 0, 0, 0], [0, 0, 0, 4], [-4, 0, 0, 0], [0, 0, 0], [1 << 32, 0, 0, 0], None):
        with pytest.raises(ValueError):
            rank(96, 256, 4, kind=1, k=7, carry_blob_bytes_by_rank=carry)
    for fields in (dict(kind=2, k=7, carry_blob_bytes_by_rank=[0]), dict(kind=0, k=7, k_hot=6),
                   dict(kind=0, k_hot=3, k_cold=3, split_row=4), dict(kind=0, k_hot=3, k_cold=4), dict(kind=0, k=9),
                   dict(kind=0, k=5, carry_blob_bytes_by_rank=[4]), dict(kind=0, k_hot=3, k_cold=5, split_row=96)):
        with pytest.raises(ValueError):
            rank(96, 256, 1, **fields)
    with pytest.raises(ValueError, match="whole 8-weight blocks"):
        rank(96, 252, 1, kind=0, k=5)
    with pytest.raises(ValueError, match="cannot cut"):
        rank(96, 256, 3, kind=0, k=5)


def test_mcw1_estimates_spread_carry_words_over_each_rank():
    from tessera.resident_pricing import mcw1_estimated_bytes, mcw1_estimated_rank_resident_bytes

    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, target_bpw=4.0) == 12288
    assert mcw1_estimated_rank_resident_bytes(96, 256, 4, kind=1, k=7, target_bpw=4.0) == [4120, 4120, 4120, 0]
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, carry_frac=0.25) == 11364 + 96 * 12
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, carry_frac=0.25, escape_per_row=2.0) == 11364 + 96 * 28
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, target_bpw=0.5) == 11364  # never below the planes
    assert mcw1_estimated_bytes(96, 256, kind=0, k=5) == 7888
    assert mcw1_estimated_rank_resident_bytes(96, 256, 2, kind=0, k=5) == [5264, 2640]
    for fields in (dict(kind=0, k=5, target_bpw=4.0), dict(kind=0, k=5, carry_frac=0.1),
                   dict(kind=1, k=7, target_bpw=4.0, carry_frac=0.1), dict(kind=1, k=7, carry_frac=1.5),
                   dict(kind=1, k=7, escape_per_row=-1.0), dict(kind=1, k=7, target_bpw=float("nan")),
                   dict(kind=1, k=7, target_bpw=True)):
        with pytest.raises(ValueError):
            mcw1_estimated_bytes(96, 256, **fields)


def test_mcw1_pricing_refuses_a_unit_past_its_u32_headers_and_a_rate_that_is_not_finite():
    """Codex R1 P1: each rank's carry fit its own bound, so two ranks could price 2**33 B each, a unit whose u32
    tile headers cannot address the sum; and an infinite rate passed the range check and overflowed in
    ``round``. Both are now ``ValueError`` by name."""
    from tessera.resident_pricing import mcw1_estimated_bytes, mcw1_rank_resident_bytes

    with pytest.raises(ValueError, match="u32"):
        mcw1_rank_resident_bytes(2 ** 24, 2048, 2, kind=1, k=4, carry_blob_bytes_by_rank=[2 ** 33, 2 ** 33])
    assert mcw1_rank_resident_bytes(2 ** 24, 2048, 2, kind=1, k=4, carry_blob_bytes_by_rank=[2 ** 33, 2 ** 32])
    for field in ("target_bpw", "escape_per_row", "carry_frac"):
        for value in (float("inf"), float("-inf"), float("nan")):
            with pytest.raises(ValueError, match=field):
                mcw1_estimated_bytes(96, 256, kind=1, k=7, **{field: value})


# ------------------------------------------------------------------------------------------- the plan
def test_mcw1_plan_entries_name_one_body_and_one_scale():
    from tessera.serving_plan import is_mcw1_entry, normalize_mcw1_entry, validate_serving_plan

    canonical = normalize_mcw1_entry(UNIFORM, KEY)
    assert canonical == {"body": "MCW1", "kind": 1, "k_hot": 3, "k_cold": 3, "split_row": 0, "alpha": 0.25}
    assert normalize_mcw1_entry(canonical, KEY) == canonical and is_mcw1_entry(canonical)
    assert normalize_mcw1_entry(TWO_BAND, KEY) == {"body": "MCW1", "kind": 1, "k_hot": 7, "k_cold": 3,
                                                   "split_row": 40, "target_bpw": 9.0}
    # The producer's own entries (prismaquant mcw1_plan_entry): k or three band fields, tp_axis column.
    validate_serving_plan({KEY: dict(UNIFORM, producer_annotations={"format": "TESSERA_MCW1_K3"}),
                           "model.language_model.embed_tokens.weight": TWO_BAND, "schema": "tessera.serving_plan.v1"})
    for entry, needle in (
        (dict(UNIFORM, grid="E4M3"), "not in an MCW1 entry"), (dict(UNIFORM, q256=1024), "not in an MCW1 entry"),
        (dict(UNIFORM, passthrough="BF16"), "not in an MCW1 entry"), (dict(UNIFORM, body="WINDOW"), "body 'MCW1'"),
        (dict(UNIFORM, kind=2), "kind"), (dict(UNIFORM, k=9), "k is 9"), (dict(UNIFORM, k=True), "k is True"),
        (dict(UNIFORM, k_hot=3), "not both"), (dict(TWO_BAND, k_cold=7), "two rates"),
        (dict(TWO_BAND, split_row=0), "two rates"), ({k: v for k, v in TWO_BAND.items() if k != "k_cold"}, "all of"),
        (dict(UNIFORM, target_bpw=4.0), "exactly one of"), ({k: v for k, v in UNIFORM.items() if k != "alpha"},
                                                            "exactly one of"),
        (dict(CLIPPED, target_bpw=4.0), r"\['alpha'\]"), (dict(UNIFORM, alpha=0.0), "finite and positive"),
        (dict(UNIFORM, alpha=float("inf")), "finite and positive"), (dict(UNIFORM, tp_axis="row"), "column"),
        (dict(UNIFORM, source_layout="unpacked_per_expert"), "not in an MCW1 entry"),
        (dict(UNIFORM, activation_contract="bf16"), "not in an MCW1 entry"),
    ):
        with pytest.raises(ValueError, match=needle):
            validate_serving_plan({KEY: entry})
    with pytest.raises(ValueError, match="routed expert stack"):
        validate_serving_plan({"model.layers.1.mlp.experts": UNIFORM})


# ------------------------------------------------------------------------------- export and serving
@pytest.mark.parametrize("entry", [UNIFORM, TWO_BAND, CLIPPED], ids=["uniform", "two_band", "kind0_two_band"])
def test_mcw1_export_is_served_through_the_plugin_at_its_price_at_tp_1_2_4(tmp_path, plugin, entry):
    """The written scheme and record carry the recipe; each vLLM rank built by TesseraConfig holds exactly
    its priced bytes, keeps no parameter, and the ranks' masked sum is the unit's decode, bit-exact."""
    from tessera.mcw1 import decode_mcw1
    from tessera.mcw1_wire import mcw1_carry_payload_bytes, parse_mcw1_header
    from tessera.resident_pricing import mcw1_rank_resident_bytes
    from tessera.serving.storage import resident_storage_bytes
    from tessera.serving.telemetry import DECODERS
    from tessera.serving_plan import normalize_mcw1_entry

    config_type, monkeypatch, distributed = plugin
    _src, out, weight = export_mcw1(tmp_path, monkeypatch, entry)
    raw = unit_of(out)
    recipe = normalize_mcw1_entry(entry, KEY)
    header = parse_mcw1_header(raw)
    bands = {key: recipe[key] for key in ("kind", "k_hot", "k_cold", "split_row")}
    assert (header.N, header.D, header.kind, header.k_hot, header.k_cold, header.split_row) == (
        ROWS, COLS, *bands.values())
    qconfig = json.loads((out / "config.json").read_text())["quantization_config"]
    group, = qconfig["config_groups"].values()
    wire = load_file(out / "model.safetensors")[TARGET + ".wire_bytes"]
    assert group["targets"] == [TARGET] and qconfig["quant_method"] == "tessera"
    assert group["scheme"] == {"structure": "embedding_gather", "tp_axis": "column", "family": "TESSERA_MCW1",
                               "body": "MCW1", **bands, "rows": ROWS, "columns": COLS,
                               "roles": [["embed_tokens", ROWS]], "wire_bytes": wire.numel()}
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    record = manifest["modules"][TARGET]
    scale = {key: recipe[key] for key in ("alpha", "target_bpw") if key in recipe}
    carry4 = [mcw1_carry_payload_bytes(raw, *rows) for rows in ((0, 48), (48, 96), (96, 130), (130, 130))]
    assert record["resident_bytes_by_rank"] == mcw1_rank_resident_bytes(
        ROWS, COLS, 4, **bands, carry_blob_bytes_by_rank=carry4 if recipe["kind"] else None)
    assert record.get("carry_blob_bytes_by_rank") == (carry4 if recipe["kind"] else None)
    assert {key: record[key] for key in (*bands, *scale, "family", "body", "wire_bytes", "container_bytes")} == {
        **bands, **scale, "family": "TESSERA_MCW1", "body": "MCW1", "wire_bytes": len(raw),
        "container_bytes": wire.numel()}
    role, = record["roles"]
    assert (role["tensor"], role["role"], role["wire_bytes"], role["blob_bytes"]) == (KEY, "embed_tokens", len(raw),
                                                                                       len(raw))
    assert role["wire_bpp"] == 8.0 * wire.numel() / (ROWS * COLS)
    assert "grid" not in record and "q256" not in record and "grid" not in group["scheme"]
    ranks = manifest["totals"]["per_rank"]["ranks"]
    assert [row["items"]["embedding_gather_bytes"] for row in ranks] == record["resident_bytes_by_rank"]
    reference = decode_mcw1(raw)
    source = torch.tensor([129, 95, 0, 96, 48, 47, 1, 110, 40, 39])
    for device, tp in [(device, tp) for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
                       for tp in (1, 2, 4)]:
        monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda tp=tp: tp)
        dispatch = config_type.from_config(qconfig)
        carry = [mcw1_carry_payload_bytes(raw, start, stop) for start, stop in
                 ([(0, ROWS)], [(0, 96), (96, ROWS)], [(0, 48), (48, 96), (96, ROWS), (ROWS, ROWS)])[tp // 2]]
        priced = mcw1_rank_resident_bytes(ROWS, COLS, tp, **bands,
                                          carry_blob_bytes_by_rank=carry if recipe["kind"] else None)
        ids = source.to(device)
        layers, gathered = [], torch.zeros(len(ids), COLS, dtype=torch.bfloat16, device=device)
        for index in range(tp):
            layer, width = vocab_rank(index, tp)
            method = layer.quant_method = dispatch.get_quant_method(layer, TARGET)
            with pytest.raises(ValueError, match="bfloat16"):
                method.create_weights(layer, COLS, [width], COLS, width * tp, torch.float16, torch.Tensor.copy_)
            method.create_weights(layer, COLS, [width], COLS, width * tp, torch.bfloat16, torch.Tensor.copy_)
            layer.wire_bytes.weight_loader(layer.wire_bytes, wire)
            layer.wire_bytes.data = layer.wire_bytes.data.to(device)  # vLLM loads the wire on the serving device
            method.process_weights_after_loading(layer)
            assert not list(layer.parameters()) and not hasattr(layer, "wire_bytes")
            assert resident_storage_bytes(method.resident_tensors(layer)) == priced[index]
            assert all(tensor.device.type == device for _, tensor in method.resident_tensors(layer))
            gathered += layer(input_=ids)
            if layer.gather.rows:
                assert layer._tessera_route_decoder == layer.gather.decoder and layer.gather.decoder in DECODERS
                assert layer._tessera_route_symbol == "MCW1Embedding.forward"
            with pytest.raises(ValueError, match="cannot project"):
                method.apply(layer, torch.zeros(1, COLS))
            layers.append(layer)
        assert torch.equal(gathered.cpu(), reference[source])
        if device == "cuda":  # the ranks' masked gather, captured once and replayed on new token IDs
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = sum(layer(input_=ids) for layer in layers)
            ids.copy_(source.flip([0]).to(device))
            graph.replay()
            assert torch.equal(captured.cpu(), reference[source.flip([0])])
    assert not torch.equal(reference, weight)  # a lossy body, so the comparison is with its own decode


@pytest.mark.parametrize(("entry", "config", "needle"), [
    (UNIFORM, {"tie_word_embeddings": True}, "tied output head"),
    (UNIFORM, {"tie_word_embeddings": None}, "tie_word_embeddings explicitly false"),
    (dict(TWO_BAND, split_row=ROWS), {}, "split_row below 130"),
])
def test_mcw1_export_refuses_what_the_gather_cannot_serve_before_writing(tmp_path, monkeypatch, entry, config,
                                                                        needle):
    with pytest.raises(SystemExit, match=needle):
        export_mcw1(tmp_path, monkeypatch, entry, **config)
    assert not (tmp_path / "out").exists()


def test_mcw1_export_refuses_a_head_or_linear_entry(tmp_path, monkeypatch):
    """WIRE.md D6: MCW1 is a row gather, so an output head or a dense Linear cannot take it."""
    src, _out, _ = export_mcw1(tmp_path, monkeypatch, UNIFORM, out="first")
    for name in ("lm_head.weight", "model.layers.0.mlp.down_proj.weight"):
        (tmp_path / "plan.json").write_text(json.dumps({KEY: "PASSTHROUGH", name: UNIFORM}))
        monkeypatch.setattr(sys, "argv", ["export", str(src), str(tmp_path / "second"), "--plan-json",
                                         str(tmp_path / "plan.json"), "--layers", "0", "--device", "cpu"])
        with pytest.raises(SystemExit, match="input embedding row gather"):
            export_serving.main()
    with pytest.raises(SystemExit, match="whole 8-column blocks"):
        export_mcw1(tmp_path / "odd", monkeypatch, UNIFORM, cols=60)


def cache_mcw1(tmp_path, src, raw, weight, *, verify_digests=True):
    """A v1 cached-unit bundle holding one MCW1 embedding unit, bound by sha256 or (internal) by size."""
    from tessera import cached_unit, serving_parts
    from tessera.checkpoint_identity import bound_by_size

    cache = tmp_path / ("cache" if verify_digests else "cache-by-size")
    cache.mkdir()
    identity = cached_unit.mcw1_input_identity(weight, KEY, TWO_BAND, verify_digests=verify_digests)
    (cache / "unit-0.wire").write_bytes(raw)
    record = cached_unit.make_unit_record(raw, identity, filename="unit-0.wire")
    source = serving_parts.source_identity(src)
    (cache / "manifest.json").write_text(json.dumps(dict(
        schema=cached_unit.CACHE_SCHEMA, source=source if verify_digests else bound_by_size(source, src),
        units={TARGET: record})))
    return cache / "manifest.json", identity, record


@pytest.fixture(scope="module")
def cached_part(tmp_path_factory):
    """One export encoded, the same export adopted from its cached unit, and one ``--partition 0/1`` part."""
    import tessera.mcw1

    tmp = tmp_path_factory.mktemp("cached")
    with pytest.MonkeyPatch.context() as patch:
        src, baseline, weight = export_mcw1(tmp, patch, TWO_BAND, out="baseline")
        raw = unit_of(baseline)
        manifest, identity, record = cache_mcw1(tmp, src, raw, weight)
        patch.setattr(tessera.mcw1, "encode_mcw1", lambda *a, **kw: pytest.fail("cached export re-encoded"))
        patch.setattr(export_serving, "encode_embedding", lambda *a, **kw: pytest.fail("cached export encoded"))
        cached = ("--cached-units", manifest)
        whole = export_mcw1(tmp, patch, TWO_BAND, *cached, out="whole")[1]
        # Every non-body tensor belongs to part 0, so one part holds this whole vocabulary-only source.
        part = export_mcw1(tmp, patch, TWO_BAND, *cached, "--partition", "0/1",
                           "--partition-runtime-image", "test/image@sha256:" + "a" * 64, out="part0")[1]
    return SimpleNamespace(tmp=tmp, src=src, raw=raw, weight=weight, identity=identity, record=record,
                           whole=whole, part=part)


def test_mcw1_cached_unit_is_adopted_without_an_encode_and_proved_in_each_part(cached_part):
    """``--cached-units`` frames the receipt's exact MCW1 bytes, and a ``--partition`` part proves the wire,
    its record, scheme and role, and every rank's price before the merge."""
    from tessera import cached_unit, serving_parts

    identity, record, raw = cached_part.identity, cached_part.record, cached_part.raw
    assert identity["recipe"]["body"] == "MCW1" and identity["calibration"] is None and identity["unit"] == TARGET
    accepted = cached_unit.verify_cached_unit(raw, record, identity)
    assert accepted.blob is raw and accepted.wire_bytes == len(raw)
    assert unit_of(cached_part.whole) == raw
    modules = json.loads((cached_part.whole / "tessera_serving_manifest.json").read_text())["modules"]
    assert modules[TARGET]["roles"][0]["cached_blob_sha256"] == record["blob_sha256"]
    merged = cached_part.tmp / "merged"
    serving_parts.merge_serving_parts([cached_part.part], merged, cached_part.src)
    assert json.loads((merged / "tessera_serving_manifest.json").read_text())["modules"] == modules


def _scheme(config):
    group, = config["quantization_config"]["config_groups"].values()
    return group["scheme"]


@pytest.mark.parametrize(("needle", "mutate"), [
    ("resident_bytes_by_rank", lambda m, c: m["modules"][TARGET].update(resident_bytes_by_rank=[1, 2, 3, 4])),
    ("k_cold", lambda m, c: m["modules"][TARGET].update(k_cold=4)),
    ("carry_blob_bytes_by_rank", lambda m, c: m["modules"][TARGET].pop("carry_blob_bytes_by_rank")),
    ("checkpoint_tensor_bytes", lambda m, c: m["modules"][TARGET].update(checkpoint_tensor_bytes=0)),
    ("total_bytes", lambda m, c: m["totals"]["per_rank"]["ranks"][0].update(total_bytes=1)),
    ("unknown", lambda m, c: _scheme(c).update(grid="E4M3")),
    ("unknown", lambda m, c: _scheme(c).update(q256=1024)),
], ids=["rank_price", "band", "carry_sizes", "checkpoint_tensor_bytes", "rank_total", "scheme_grid", "scheme_q256"])
def test_a_forged_mcw1_part_claim_is_refused_by_name(cached_part, needle, mutate):
    """Codex R1 P0/P1: each part claim about an MCW1 embedding is held to the written unit, the runtime's own
    scheme validator and the sum of its rank items; ``checkpoint_tensor_bytes`` (a tied_vocab field) would
    understate the disk bytes of a gather."""
    from tessera import serving_parts

    manifest_path = cached_part.part / "tessera_serving_manifest.json"
    config_path = cached_part.part / "tessera_part_config.json"
    honest = {path: path.read_text() for path in (manifest_path, config_path)}
    manifest, config = json.loads(honest[manifest_path]), json.loads(honest[config_path])
    mutate(manifest, config)
    try:
        manifest_path.write_text(json.dumps(manifest))
        config_path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match=needle):
            serving_parts.validate_serving_part(cached_part.part, cached_part.src, partition=(0, 1))
    finally:
        for path, text in honest.items():
            path.write_text(text)
    serving_parts.validate_serving_part(cached_part.part, cached_part.src, partition=(0, 1))


def test_only_the_declared_mcw1_member_skips_the_container_head(tmp_path):
    """Codex R1 P0: the shared-table scan skipped each member that starts with ``MCW1``, so MCW1 bytes in a
    dense wire passed partition verification. Only the ``embed_tokens`` member of a declared MCW1
    embedding_gather may hold an MCW1 unit; every other member is read as a container head."""
    from tessera.fused import pack_fused
    from tessera.mcw1 import encode_mcw1
    from tessera.serving_parts import _module_wire_tables

    raw = encode_mcw1(torch.randn(ROWS, COLS, generator=torch.Generator().manual_seed(4)), k=3, kind=0, alpha=1.0)

    def scan(module, member):
        name = "model.layers.0.mlp.down_proj" if module["structure"] == "dense" else TARGET
        wire = name + ".wire_bytes"
        save_file({wire: torch.frombuffer(bytearray(pack_fused([(member, ROWS, raw)])), dtype=torch.uint8)},
                  tmp_path / "model.safetensors")
        return _module_wire_tables("partition 0", tmp_path, {wire: "model.safetensors"}, {name: module})

    declared = {"structure": "embedding_gather", "family": "TESSERA_MCW1", "body": "MCW1"}
    assert scan(declared, "embed_tokens") == {}
    for module, member in (({"structure": "dense", "family": "TESSERA_FP8"}, "down_proj"),
                           (dict(declared, family="TESSERA_FP8", body="WINDOW"), "embed_tokens"),
                           (declared, "lm_head")):
        with pytest.raises(ValueError, match="partition 0"):
            scan(module, member)


def test_cached_mcw1_adoption_holds_its_source_by_the_bundles_own_binding(cached_part, monkeypatch):
    """Codex R1 P1 (tessera#3157): a cache bound by sha256 refuses a source table of the same shape and dtype
    whose values changed; a cache bound by size adopts by shape and dtype, and a release
    (``--verify-digests``) refuses a cache bound by size."""
    src, raw, weight, tmp = cached_part.src, cached_part.raw, cached_part.weight, cached_part.tmp
    changed = tmp / "changed-source"
    changed.mkdir()
    (changed / "config.json").write_text((src / "config.json").read_text())
    edited = weight.clone()
    edited[0, 0] += 1
    save_file({KEY: edited, "lm_head.weight": weight.flip([0])}, changed / "model.safetensors")
    manifest, _identity, _record = cache_mcw1(changed, changed, raw, weight)
    plan = tmp / "plan.json"
    for argv, needle in ((["--cached-units", manifest], "source identity mismatch"),
                         (["--cached-units", cache_mcw1(changed, changed, raw, weight, verify_digests=False)[0],
                           "--verify-digests"], "a release export needs caches bound by sha256")):
        monkeypatch.setattr(sys, "argv", ["export", str(changed), str(tmp / f"refused-{len(argv)}"), "--plan-json",
                                         str(plan), "--layers", "0", "--device", "cpu", "--fit-tp-size", "4",
                                         *map(str, argv)])
        with pytest.raises((ValueError, SystemExit), match=needle):
            export_serving.main()
    (tmp / "by-size").mkdir()
    by_size = cache_mcw1(tmp / "by-size", src, raw, weight, verify_digests=False)[0]
    adopted = export_mcw1(tmp, monkeypatch, TWO_BAND, "--cached-units", by_size, out="adopted-by-size")[1]
    assert unit_of(adopted) == raw


def test_mcw1_cached_identity_binds_its_recipe_and_its_wire_both_ways():
    from tessera import cached_unit
    from tessera.mcw1 import encode_mcw1

    weight = torch.randn(ROWS, COLS, generator=torch.Generator().manual_seed(1)).bfloat16()
    raw = encode_mcw1(weight, k=3, kind=1, alpha=0.25)
    identity = cached_unit.mcw1_input_identity(weight, KEY, UNIFORM)
    record = cached_unit.make_unit_record(raw, identity, filename="unit.wire")
    cached_unit.verify_cached_unit(raw, record, identity)
    with pytest.raises(ValueError, match="come together"):
        cached_unit.make_unit_record(raw, dict(identity, recipe=dict(identity["recipe"], body="WINDOW")),
                                     filename="unit.wire")
    # The scale is data, not a header field: the receipt's identity is what binds it.
    with pytest.raises(ValueError, match="recipe identity mismatch"):
        cached_unit.verify_cached_unit(raw, record, dict(identity, recipe=dict(identity["recipe"], alpha=0.5)))
    with pytest.raises(ValueError, match="come together"):
        cached_unit.make_unit_record(b"TSRA" + raw[4:], identity, filename="unit.wire")
    with pytest.raises(ValueError, match="calibration"):
        cached_unit.make_unit_record(raw, dict(identity, calibration={}), filename="unit.wire")
    # The record binds the bytes; adoption parses them and holds their shape and bands to the plan.
    from tessera.embedding_export import Mcw1EmbeddingPlan, pack_embedding

    for recipe, rows in ((dict(identity["recipe"], k_hot=4, k_cold=4), ROWS), (identity["recipe"], 96)):
        cached_unit.make_unit_record(raw, dict(identity, recipe=recipe), filename="unit.wire")
        with pytest.raises(ValueError, match="the plan needs"):
            pack_embedding(raw, Mcw1EmbeddingPlan(recipe, rows, COLS), fit_tp=2, stock_twin=False)
    other = encode_mcw1(weight, k=3, kind=1, alpha=0.5)
    with pytest.raises(ValueError, match="size/sha256"):
        cached_unit.verify_cached_unit(other, record, identity)


# ----------------------------------------------------------------------------------- the serving side
def test_mcw1_scheme_is_admitted_only_as_an_input_gather():
    from tessera.metadata import BF16_ACTIVATION_CONTRACT
    from tessera.serving.scheme import is_tessera_scheme, validate_tessera_scheme

    scheme = {"structure": "embedding_gather", "tp_axis": "column", "family": "TESSERA_MCW1", "body": "MCW1",
              "kind": 1, "k_hot": 7, "k_cold": 3, "split_row": 40, "rows": ROWS, "columns": COLS,
              "roles": [["embed_tokens", ROWS]], "wire_bytes": 4096}
    assert is_tessera_scheme(scheme)
    assert validate_tessera_scheme(scheme, TARGET)["activation_contract"] == BF16_ACTIVATION_CONTRACT
    for change in ({"structure": "dense"}, {"structure": "tied_vocab"}, {"structure": "routed_moe"},
                   {"body": "WINDOW"}):
        assert not is_tessera_scheme(dict(scheme, **change))
        with pytest.raises(ValueError, match="TESSERA_MCW1"):
            validate_tessera_scheme(dict(scheme, **change), TARGET)
    with pytest.raises(ValueError, match="TESSERA_MCW1"):
        validate_tessera_scheme(scheme, "lm_head", lm_head=True)
    for change, needle in (({"kind": 2}, "kind"), ({"k_hot": 9}, "rates"), ({"k_cold": 7}, "one band"),
                           ({"split_row": ROWS}, "split_row"), ({"split_row": 0}, "one band"),
                           ({"columns": 60}, "8-column"), ({"tp_axis": "row"}, "tp_axis"),
                           ({"roles": [["embed_tokens", 64], ["embed_tokens", 66]]}, "one"),
                           ({"grid": "E4M3"}, "unknown"), ({"q256": 1024}, "unknown"),
                           ({"activation_contract": "fp8_per_token_dynamic"}, "unknown"),
                           ({"wire_bytes": 0}, "positive")):
        with pytest.raises(ValueError, match=needle):
            validate_tessera_scheme(dict(scheme, **change), TARGET)


def test_an_empty_mcw1_rank_holds_nothing_and_gathers_zeros():
    from tessera.mcw1 import encode_mcw1
    from tessera.serving.embedding import MCW1EmbeddingShard

    raw = encode_mcw1(torch.randn(ROWS, COLS, generator=torch.Generator().manual_seed(2)), k=4, kind=0, alpha=1.0)
    empty = MCW1EmbeddingShard(raw, ROWS, ROWS, "cpu", torch.bfloat16)
    assert not list(empty.buffers()) and empty.rows == 0
    out = empty(torch.tensor([[0, 5]]))
    assert out.shape == (1, 2, COLS) and out.dtype == torch.bfloat16 and not out.any()
    for dtype in (torch.float16, torch.float32):
        with pytest.raises(ValueError, match="bfloat16"):
            MCW1EmbeddingShard(raw, 0, 64, "cpu", dtype)
    kind0 = MCW1EmbeddingShard(raw, 0, 64, "cpu", torch.bfloat16)
    assert [name for name, _ in kind0.named_buffers()] == ["scales", "labels"]
    with pytest.raises(RuntimeError, match="embedding token ID"):
        kind0(torch.tensor([64]))


def test_a_tile_header_that_leaves_the_unit_ends_is_refused_before_a_slice_or_a_shard():
    """Codex R1 P0: the slicer rebases each window on its first word, so a unit whose headers run [w, w, w, w]
    instead of [0, w, w, w] gave row 0 an empty carry and a valid slice. The headers are now held to the
    unit's ends (0 and the carry payload) and to their order before any slice, price or shard."""
    import struct

    from tessera.errors import SchemaError
    from tessera.mcw1 import encode_mcw1
    from tessera.mcw1_wire import mcw1_carry_payload_bytes, parse_mcw1, parse_mcw1_header, slice_mcw1_rows
    from tessera.serving.embedding import MCW1EmbeddingShard

    weight = torch.zeros(3, COLS)
    weight[0, 0] = 100.0  # one spike: row 0 carries, the two all-zero rows hold +0.0 scales and no carry
    raw = encode_mcw1(weight, k=1, kind=1, alpha=0.25)
    header = parse_mcw1_header(raw)
    words = struct.unpack_from("<4I", raw, header.hdr_offset)
    assert words[0] == 0 < words[1] == words[2] == words[3] == header.carry_payload_bytes // 4
    for index, value in ((0, words[1]), (1, words[1] + 1)):  # a start past 0; a header past the payload
        bad = bytearray(raw)
        struct.pack_into("<I", bad, header.hdr_offset + 4 * index, value)
        bad = bytes(bad)
        with pytest.raises(SchemaError):
            parse_mcw1(bad)
        for start, stop in ((0, 3), (0, 1), (1, 3)):
            with pytest.raises(SchemaError, match="tile headers"):
                slice_mcw1_rows(bad, start, stop)
        with pytest.raises(SchemaError, match="tile headers"):
            mcw1_carry_payload_bytes(bad, 0, 1)
        with pytest.raises(SchemaError, match="tile headers"):
            MCW1EmbeddingShard(bad, 0, 3, "cpu", torch.bfloat16)
    assert mcw1_carry_payload_bytes(raw, 0, 1) == 4 * words[1] and slice_mcw1_rows(raw, 0, 3) == raw
