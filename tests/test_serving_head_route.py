"""The LM head through the Tessera dense route (tessera#750 WP3).

``head_route.build_tessera_head_method`` hands a declared ``ParallelLMHead``
the family's dense method.  vLLM calls that method on the head exactly as it
calls it on a Linear, but positionally from ``VocabParallelEmbedding``:
``create_weights(layer, embedding_dim, [num_embeddings_per_partition],
embedding_dim, num_embeddings_padded, params_dtype=..., weight_loader=...)``.
The T8 tests use a head-shaped layer and the stock FP8 product. The T16
and T4 tests use vLLM's head constructor and weight loader on both TP2 ranks.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _nvfp4_stock import stock_w4a4_product
from serving_fp8_route_support import (_LAST_A, _encode_module, _install_vllm_stubs,  # noqa: E402
                                    _reference_fp8_quant, requires_cuda)
from tessera.serving import lane as serving_lane                     # noqa: E402
from tessera.serving import native_ops                               # noqa: E402
from tessera.serving.head_route import build_tessera_head_method     # noqa: E402
from tessera.serving.scheme import MODE_RESIDENT, MODE_STREAMED, TESSERA_FP8, TESSERA_MODE_ENV  # noqa: E402

PREFIX = "language_model.lm_head"


@pytest.fixture(autouse=True)
def _fresh_env(monkeypatch):
    serving_lane.reset_for_tests()
    monkeypatch.delenv(TESSERA_MODE_ENV, raising=False)
    yield
    serving_lane.reset_for_tests()


class _Head(torch.nn.Module):
    """``ParallelLMHead`` at ``create_weights``: TP coordinates and an
    unpadded vocabulary, no ``prefix`` (vLLM's embedding classes store none)."""

    def __init__(self, vocab: int, tp_rank: int, tp_size: int):
        super().__init__()
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.org_vocab_size = self.num_embeddings = self.num_embeddings_padded = vocab
        self.num_embeddings_per_partition = vocab // tp_size


def _drive_head(monkeypatch, mode, *, vocab=512, cols=1024, tp=(0, 1), m=8, seed=0):
    serving_lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, mode)
    _install_vllm_stubs(monkeypatch)
    monkeypatch.setattr(native_ops, "native_fp8_quant", _reference_fp8_quant)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda context: None)
    blob, scheme, _weight, _scale, ref_w = _encode_module([("lm_head", vocab)], cols=cols, seed=seed)
    rank, size = tp
    head = _Head(vocab, rank, size)
    method = build_tessera_head_method(scheme, PREFIX, mode, head)
    assert type(method).__name__ == "TesseraFp8LinearMethod"
    per = vocab // size
    # VocabParallelEmbedding's call, positionally as vLLM makes it.
    method.create_weights(head, cols, [per], cols, vocab, params_dtype=torch.bfloat16,
                          weight_loader=None)
    head.wire_bytes.data = torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone()
    head.to(torch.device("cuda"))
    method.process_weights_after_loading(head)
    x = torch.randn(m, cols, dtype=torch.bfloat16, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(seed + 1))
    got = method.apply(head, x)
    want = (_LAST_A["value"] @ ref_w[rank * per:(rank + 1) * per].t()).to(torch.bfloat16)
    return got, want, head


def _rel(got, want):
    return (got.float() - want.float()).abs().max().item() / max(want.float().abs().max().item(), 1e-9)


@requires_cuda
@pytest.mark.parametrize("mode", [MODE_RESIDENT, MODE_STREAMED])
@pytest.mark.parametrize("tp", [(0, 1), (0, 2), (1, 2)], ids=["tp1", "tp2-rank0", "tp2-rank1"])
def test_each_rank_serves_its_vocabulary_rows(monkeypatch, mode, tp):
    got, want, head = _drive_head(monkeypatch, mode, tp=tp)
    per = 512 // tp[1]
    assert tuple(got.shape) == (8, per) and got.dtype == torch.bfloat16
    assert head.tessera_rows == per and head.tessera_family == TESSERA_FP8
    assert _rel(got, want) < 8e-3


@requires_cuda
def test_the_two_ranks_are_the_one_rank_head_split(monkeypatch):
    """What ``LogitsProcessor`` gathers is the one-rank head's logits."""
    whole, _, _ = _drive_head(monkeypatch, MODE_RESIDENT, tp=(0, 1))
    halves = [_drive_head(monkeypatch, MODE_RESIDENT, tp=(r, 2))[0] for r in (0, 1)]
    assert _rel(torch.cat(halves, dim=1), whole) < 8e-3


@requires_cuda
def test_the_route_trace_names_the_head(monkeypatch):
    from tessera.serving.telemetry import read_route

    _got, _want, head = _drive_head(monkeypatch, MODE_RESIDENT)
    assert head.prefix == PREFIX
    record = read_route(head)
    assert record is not None and record["state"] == "served" and record["kind"] == "dense"
    assert record["policy"] == f"{TESSERA_FP8}:{MODE_RESIDENT}"


@requires_cuda
@pytest.mark.parametrize(("family", "grid_name"), [("TESSERA_BF16", "BF16"),
                                                   ("TESSERA_NVFP4", "E2M1x2")])
def test_vllm_head_loads_and_projects_both_vocab_shards(monkeypatch, family, grid_name):
    """Use vLLM's head constructor, weight loader and bias shard on each TP2 rank."""
    from dataclasses import asdict
    from types import SimpleNamespace

    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("the native vocab-head integration runs on SM121")
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from tessera import alphabet, export, fused, stock
    from tessera.unit_artifact import read_unit_artifact

    vocab, cols = 256, 256
    grid = alphabet.grid_for_name(grid_name)
    recipe = export.served_recipe(grid, 768)
    weights = torch.randn(vocab, cols, device="cuda",
                          generator=torch.Generator(device="cuda").manual_seed(1334))
    encoded, unit, forests = export.encode_linear_planes(
        weights, grid=grid, q256=768, name="lm_head", verify=False, **asdict(recipe))
    wire = fused.pack_fused([("lm_head", vocab, encoded.blob)])
    scheme = dict(family=family, grid=grid_name, body="WINDOW", plane=recipe.scale_plane.name,
                  q256=768, rows=vocab, columns=cols, roles=[["lm_head", vocab]], wire_bytes=len(wire))
    monkeypatch.setenv(TESSERA_MODE_ENV, MODE_RESIDENT)

    def get_quant_method(layer, prefix):
        assert prefix == PREFIX
        return build_tessera_head_method(scheme, prefix, MODE_RESIDENT, layer)

    config = SimpleNamespace(online_quantization_config=None, get_quant_method=get_quant_method)

    x = weights.new_zeros((3, cols), dtype=torch.bfloat16)
    x[0, 0], x[1, -1] = 3, -3
    x[2, 0], x[2, 1] = 3.125, 0.8125  # Both round in the same FP4 block.
    reference = read_unit_artifact(encoded.blob, device="cuda")
    unquantized = (x.double() @ reference.double().T).bfloat16()
    logits = unquantized
    if family == "TESSERA_NVFP4":
        input_global_scale = weights.new_tensor([2.0])
        tile = stock.materialize_stock(unit, forests, export.DEFAULT_CODE)
        epilogue = 1 / (input_global_scale * tile["weight_global_scale"].to(input_global_scale))
        logits = stock_w4a4_product(x, input_global_scale, tile["weight_packed"],
                                    tile["weight_scale"], epilogue)
    bias = torch.linspace(-1, 1, vocab, dtype=torch.bfloat16, device="cuda")
    for rank in (0, 1):
        monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=rank, world_size=2))
        head = ParallelLMHead(vocab, cols, bias=True, params_dtype=torch.bfloat16,
                              quant_config=config, prefix=PREFIX).cuda()
        head.weight_loader(head.wire_bytes, torch.frombuffer(bytearray(wire), dtype=torch.uint8))
        head.weight_loader(head.bias, bias)
        if family == "TESSERA_NVFP4":
            head.weight_loader(head.trellis_input_global_scale, input_global_scale)
        method = head.quant_method
        method.process_weights_after_loading(head)
        local = slice(rank * vocab // 2, (rank + 1) * vocab // 2)
        if family == "TESSERA_NVFP4":
            assert not torch.equal(logits[2, local], unquantized[2, local])
        for m in (1, 2, 3):
            for local_bias in (None, head.bias):
                got = method.apply(head, x[:m], bias=local_bias)
                want = logits[:m, local] if local_bias is None else (logits + bias)[:m, local]
                assert got.dtype == torch.bfloat16
                assert torch.equal(got, want)
