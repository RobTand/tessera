"""Consumer-visible checks for the small projection artifacts and numeric screen."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import types

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import tessera_projection_smoke as smoke


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    return smoke.prepare(tmp_path_factory.mktemp("projection-smoke") / "artifact")


def _alter_manifest(path, mutator):
    value = json.loads(path.read_text())
    changed = copy.deepcopy(value)
    mutator(changed)
    return value, changed


def test_cpu_dry_run_reads_every_route_and_bias(artifact, tmp_path):
    out = tmp_path / "dry.json"
    assert smoke.main(["--artifact", str(artifact.parent), "--dry-run", "--mode", "graph", "--m", "1", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["device_forward"] is False
    assert report["status"] == "cpu-input-proof"
    assert len(report["modules"]) == len(smoke.CASES)
    assert all(row["input_shape"] == [1, row["columns"]] for row in report["modules"])
    assert all(set(row["wire_bytes"]) == {"T-8", "T-16"} for row in report["modules"])
    inputs = smoke.read_inputs(artifact, 3)
    for item in inputs:
        if item["row"]["prefix"].startswith("visual."):
            assert item["bias"].abs().sum() > 0


@pytest.mark.parametrize("defect", ["missing", "duplicate", "shape", "role_order", "digest"])
def test_cpu_dry_run_refuses_consumer_input_defects(artifact, defect):
    def damage(value):
        if defect == "missing":
            value["modules"].pop()
        elif defect == "duplicate":
            value["modules"][-1] = copy.deepcopy(value["modules"][0])
        elif defect == "shape":
            value["modules"][0]["columns"] += 1
        elif defect == "role_order":
            value["modules"][0]["roles"][-2:] = value["modules"][0]["roles"][-2:][::-1]
        else:
            value["modules"][0]["routes"]["T-8"]["sha256"] = "0" * 64
    original, changed = _alter_manifest(artifact, damage)
    smoke._json(artifact, changed)
    try:
        with pytest.raises(ValueError, match="exactly once|shape or role order|integrity"):
            smoke.read_inputs(artifact, 3)
    finally:
        smoke._json(artifact, original)


@pytest.mark.parametrize("defect", ["width", "dtype", "bias"])
def test_cpu_dry_run_reads_and_refuses_bad_tensor_bytes(tmp_path, defect):
    artifact = smoke.prepare(tmp_path / "artifact")
    manifest = json.loads(artifact.read_text())
    row = next(r for r in manifest["modules"] if r["prefix"].startswith("visual."))
    file = artifact.parent / row["file"]
    original = load_file(str(file))
    damaged = {name: tensor.clone() for name, tensor in original.items()}
    if defect == "width":
        damaged["input"] = damaged["input"][:, :-1].contiguous()
    elif defect == "dtype":
        damaged["input"] = damaged["input"].float()
    else:
        damaged["bias"].zero_()
    save_file(damaged, str(file))
    try:
        with pytest.raises(ValueError, match="invalid input|nonzero"):
            smoke.read_inputs(artifact, 3)
    finally:
        save_file(original, str(file))


@pytest.mark.parametrize("family", ["T-8", "T-16"])
def test_wire_reader_preserves_numeric_rows_and_role_order(artifact, family):
    from tessera.alphabet import BF16_GRID, E4M3_GRID
    inputs = smoke.read_inputs(artifact, 3)
    index = 0
    item = inputs[index]
    row = item["row"]
    grid = E4M3_GRID if family == "T-8" else BF16_GRID
    expected = []
    for role_index, (_name, rows) in enumerate(row["roles"]):
        unit = smoke._unit(rows, row["columns"], grid, 211 + index * 17 + role_index)
        codes = unit.codes.long()
        native = torch.tensor(grid.native, dtype=torch.long)
        values = torch.tensor(grid.values, dtype=torch.float32)[native[codes]]
        weight = values * unit.scale_rows.float()[:, None]
        expected.append(weight)
    got = smoke._dense_weight(item["parsed"][family], smoke.FAMILIES[family][0])
    assert torch.equal(got, torch.cat(expected)), "A decoded role changed its source rows or row scale"
    # The two replicated KDA roles must remain complete on both TP ranks.
    assert row["roles"][-2:] == [["f_a_proj", 128], ["g_a_proj", 128]]
    assert not torch.equal(got[-256:-128], got[-128:])


@pytest.fixture
def bf16_pair():
    from tessera.alphabet import BF16_GRID
    from tessera.decode import materialize_bf16
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact

    unit = smoke._unit(128, 128, BF16_GRID, 211)
    unit.scale_rows.fill_(1.0)
    unit.scale_global = torch.nextafter(torch.tensor(1.0, dtype=torch.float32), torch.tensor(2.0, dtype=torch.float32)).item()
    _weight, _exported, blob = build_unit_artifact(unit, "weights_proj", BF16_GRID, 1024, fixture_id=None)
    parsed = parse_unit_artifact(blob, device="cpu")
    values, scale = materialize_bf16(parsed.unit, parsed.forests, parsed.code)
    return blob, [("weights_proj", parsed)], values, scale


def test_fp64_reference_keeps_raw_bf16_and_fp32_scale_precision(bf16_pair):
    _blob, parsed, values, scale = bf16_pair
    expected = values.double() * scale.double()[:, None]
    fp32_product = (values.float() * scale[:, None]).double()
    assert not torch.equal(expected, fp32_product), "The wire must distinguish FP64 reference precision from the FP32 cache"
    got = smoke._reference_weight(parsed, "TESSERA_BF16", "cpu")
    assert got.dtype == torch.float64
    assert torch.equal(got, expected), "The numerical oracle rounded an effective weight before its FP64 dot"


def test_indexer_reference_matches_the_exact_fp32_direct_consumer(bf16_pair):
    from tessera.projection import direct_consumer_weight

    blob, parsed, _values, _scale = bf16_pair
    prefix = next(prefix for prefix, kind, _columns, _roles in smoke.CASES if kind == "indexer")
    expected = direct_consumer_weight(blob, prefix, "weights_proj", "TESSERA_BF16", device="cpu")
    got = smoke._dense_weight(parsed, "TESSERA_BF16")
    assert got.dtype == expected.dtype == torch.float32
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32)), "The exact indexer reference changed its canonical FP32 buffer"


def test_numeric_screen_refuses_wrong_head_gate_dtype_and_values():
    expected = torch.tensor([[0.25, -0.75]], dtype=torch.float32)
    with pytest.raises(AssertionError, match="dtype"):
        smoke.compare(expected.bfloat16(), expected, name="head gate", dtype=torch.float32, exact=True)
    with pytest.raises(AssertionError, match="bits changed"):
        smoke.compare(expected + 0.125, expected, name="head gate", dtype=torch.float32, exact=True)


def test_numeric_screen_refuses_error_below_the_old_fixed_limit():
    left = torch.full((1, 16), 0.001, dtype=torch.bfloat16).double()
    weight = torch.ones(1, 16, dtype=torch.bfloat16).double()
    reference, bound = smoke.fb.dense_bound("value", left, weight, 16, 16)
    bad = reference.bfloat16() + torch.tensor(0.01, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="derived bound"):
        smoke.compare(bad, reference, name="dense", dtype=torch.bfloat16, bound=bound)


def test_numeric_screen_refuses_missing_vision_bias():
    left = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16).double()
    weight = torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.bfloat16).double()
    reference, error = smoke.fb.dense_bound("value", left, weight, 2, 2)
    biased, bound = smoke._bias_bound(reference, error, torch.tensor([[0.25, -0.25]]).double())
    with pytest.raises(AssertionError, match="vision"):
        smoke.compare(reference.bfloat16(), biased, name="vision", dtype=torch.bfloat16, bound=bound)


def test_bitwise_screen_distinguishes_signed_zero():
    with pytest.raises(AssertionError, match="bits changed"):
        smoke.compare(torch.tensor([-0.0]), torch.tensor([0.0]), name="stock", dtype=torch.float32, exact=True)


def test_numeric_screen_refuses_nonfinite_output():
    with pytest.raises(AssertionError, match="nonfinite"):
        smoke.compare(torch.tensor([[float("nan")]]), torch.zeros(1, 1), name="router", dtype=torch.float32)


def test_resident_footprint_counts_shared_tail_storage_once():
    layer = torch.nn.Module()
    layer.register_parameter("weight", torch.nn.Parameter(torch.ones(8, 16)))
    layer.register_buffer("tail", layer.weight.detach()[4:])
    layer.register_buffer("transposed_tail", layer.tail.t())
    footprint = smoke.resident_tensors(layer)
    assert footprint["bytes_by_device"] == {"cpu": 8 * 16 * 4}
    assert sum(row["unique_storage"] for row in footprint["tensors"]) == 1


def test_projection_artifact_stays_inside_the_fp32_accumulation_domain(artifact):
    from tessera.serving.bf16_route import prepare_tessera_bf16_module

    maximum = torch.finfo(torch.float32).max
    for item in smoke.read_inputs(artifact, 3):
        module = prepare_tessera_bf16_module(item["parsed"]["T-16"], device="cpu")
        values = module.decode().double()
        scale = module.row_scale().double()
        source = item["input"].double()
        columns = source.shape[1]
        magnitude = source.abs() @ values.abs().t()
        accumulated = magnitude * (1 + smoke.fb.gamma(2 * columns + 2, smoke.fb.U_ACC))
        effective = values.abs() * scale[:, None].abs()
        assert bool((accumulated <= maximum).all()), "The BF16 fixture can overflow a valid FP32 dot before its epilogue"
        assert bool((effective <= maximum).all()), "The canonical FP32 consumer buffer can overflow"
        assert bool((accumulated * scale[None, :].abs() <= maximum).all()), "The BF16 fixture can overflow its FP32 epilogue"


def _e2m1x2_member(name, rows, columns, q256, seed):
    """A real E2M1x2 WINDOW unit over the LUT plane, with nonuniform codes and scales."""
    from fractions import Fraction
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.encode import EncodedUnit
    from tessera.grammar import bresenham_rate_schedule
    from tessera.manifest import BodyKind, ScalePlaneKind
    from tessera.unit_artifact import build_unit_artifact

    rates = bresenham_rate_schedule(Fraction(q256 * 2, 256), columns, cap=8)
    generator = torch.Generator().manual_seed(seed)
    zeros = torch.zeros(rows // 2, columns, dtype=torch.long)
    body = torch.randint(0, 256, zeros.shape, generator=generator) % torch.tensor([1 << r for r in rates])
    empty = torch.empty(0, dtype=torch.long)
    unit = EncodedUnit(
        rates=rates, anchors=zeros, codes=zeros, body_bits=body.to(torch.uint8), completion_bits=zeros,
        scale_base=torch.empty(0, dtype=torch.uint8),
        scale_refine=torch.randint(0, 16, (rows * columns // 16,), generator=generator, dtype=torch.uint8),
        release_index=empty, release_code=empty, sse=0.0, completion_limit=0, span=1,
        scale_plane=ScalePlaneKind.LUT, scale_lut=torch.arange(0x20, 0x30, dtype=torch.uint8),
        scale_global=2.0 ** -seed, body=BodyKind.WINDOW, window_bits=14,
        window_codes=(torch.arange(1 << 14) % 256).to(torch.uint8))
    return build_unit_artifact(unit, name, tuple_grid(E2M1_GRID, 2), q256 * 2, fixture_id=None)[2]


_INDEXER = "model.layers.3.self_attn.indexer.wk_weights_proj"
_MLA = "model.layers.3.self_attn.kv_b_proj"


def _serve_nvfp4(monkeypatch, prefix, roles, *, columns=256, tp=(0, 1), axis=None, prepared=None,
                 wire_roles=None, members=None):
    """Load one NVFP4 layer through the direct-consumer adapter; return it and its members."""
    from tessera.fused_frame import pack_fused
    from tessera.metadata import TESSERA_NVFP4
    from tessera.serving import nvfp4_route, projection_routes
    from tessera.serving.scheme import MODE_RESIDENT

    q256 = 448
    if members is None:
        members = [(name, rows, _e2m1x2_member(name, rows, columns, q256, seed))
                   for seed, (name, rows) in enumerate(wire_roles or roles)]
    wire = pack_fused(members)
    scheme = {"family": TESSERA_NVFP4, "grid": "E2M1x2", "body": "WINDOW", "plane": "LUT",
              "span": 1, "q256": q256, "rows": sum(rows for _, rows in roles), "columns": columns,
              "wire_bytes": len(wire), "roles": [[name, rows] for name, rows in roles]}
    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.LinearMethodBase = object
    parameter = types.ModuleType("vllm.model_executor.parameter")
    parameter.BasevLLMParameter = lambda data, **_: torch.nn.Parameter(data, requires_grad=False)
    for name, module in (("vllm.model_executor.layers.linear", linear),
                         ("vllm.model_executor.parameter", parameter)):
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("_install_indexer", "_install_mla"):
        monkeypatch.setattr(projection_routes, name, lambda: None)
    method = nvfp4_route.build_tessera_nvfp4_method(scheme, prefix, MODE_RESIDENT)
    layer = torch.nn.Module()
    layer.tp_rank, layer.tp_size = tp
    method.create_weights(layer, columns // tp[1] if axis == "column" else columns,
                          [rows // tp[1] if axis == "row" else rows for _, rows in roles],
                          columns, scheme["rows"], torch.bfloat16)
    layer.wire_bytes.data = torch.frombuffer(bytearray(wire), dtype=torch.uint8).clone()

    def prepare(loaded):
        # The CUDA role preparation is replaced; its effects on the layer are kept.
        del loaded.wire_bytes
        if prepared is not None:
            loaded.tessera_a4_roles = prepared

    method.process_weights_after_loading = prepare
    projection_routes.adapt_method(method, scheme, prefix, layer).process_weights_after_loading(layer)
    return layer, members


@pytest.mark.parametrize("prefix,roles,buffer,columns,tp,axis", [
    (_INDEXER, (("wk", 64), ("weights_proj", 32)), "tessera_indexer_weights", 256, (0, 1), None),
    (_MLA, (("kv_b_proj", 64),), "tessera_projection_weight", 256, (0, 1), None),
    (_MLA, (("kv_b_proj", 64),), "tessera_projection_weight", 256, (1, 2), "row"),
    (_MLA, (("kv_b_proj", 64),), "tessera_projection_weight", 512, (1, 2), "column")],
    ids=["indexer", "mla", "mla-tp2-row", "mla-tp2-column"])
def test_nvfp4_direct_consumer_serves_the_priced_wire(monkeypatch, prefix, roles, buffer, columns, tp, axis):
    from tessera import stock
    from tessera.metadata import TESSERA_NVFP4
    from tessera.projection import direct_consumer_weight
    from tessera.unit_artifact import parse_unit_artifact

    layer, members = _serve_nvfp4(monkeypatch, prefix, roles, columns=columns, tp=tp, axis=axis)
    (role, rows, member), = [m for m in members if m[0] in ("weights_proj", "kv_b_proj")]
    parsed = parse_unit_artifact(member, device="cpu")
    reference = stock.stock_dequant(stock.materialize_stock(parsed.unit, parsed.forests, parsed.code))
    producer = direct_consumer_weight(member, prefix, role, TESSERA_NVFP4)
    if axis is not None:
        dim = 0 if axis == "row" else 1
        width = (rows if axis == "row" else columns) // tp[1]
        reference, producer = (w.narrow(dim, tp[0] * width, width) for w in (reference, producer))
    served = getattr(layer, buffer)
    if role == "weights_proj":
        reference, producer = reference.t().contiguous(), producer.t()
    assert served.dtype == producer.dtype
    assert served.shape == producer.shape
    assert torch.equal(served, reference.to(served.dtype))
    assert torch.equal(served, producer)


@pytest.mark.parametrize("prefix,roles,buffer", [
    (_INDEXER, (("wk", 64), ("weights_proj", 32)), "tessera_indexer_weights"),
    (_MLA, (("kv_b_proj", 64),), "tessera_projection_weight"),
], ids=["indexer", "mla"])
def test_nvfp4_direct_consumer_reads_shared_alphabet(monkeypatch, tmp_path, prefix, roles, buffer):
    from tessera.errors import SchemaError
    from tessera.shared_alphabet import SIDECAR_NAME, strip_shared_alphabet, write_shared_tables

    model = types.SimpleNamespace(model=str(tmp_path))
    config = types.ModuleType("vllm.config")
    config.get_current_vllm_config_or_none = lambda: types.SimpleNamespace(model_config=model)
    monkeypatch.setitem(sys.modules, "vllm.config", config)

    inline, members = _serve_nvfp4(monkeypatch, prefix, roles)
    stripped, tables = [], {}
    for name, rows, blob in members:
        wire, digest, table = strip_shared_alphabet(blob)
        stripped.append((name, rows, wire))
        tables[digest] = table

    with pytest.raises(SchemaError, match=rf"shared_alphabet_sha256 {next(iter(tables))}: .*no table"):
        _serve_nvfp4(monkeypatch, prefix, roles, members=stripped)
    write_shared_tables(tmp_path / SIDECAR_NAME, tables)
    shared, _ = _serve_nvfp4(monkeypatch, prefix, roles, members=stripped)
    assert torch.equal(getattr(shared, buffer), getattr(inline, buffer))


def _cuda_roles(device):
    from tessera.routed_fused_e2m1 import DenseE2M1Role

    t = torch.empty(1, device=device)
    plane = torch.empty(1, 64 * 256 // 32, dtype=torch.uint8, device=device)
    return [DenseE2M1Role(64, 256, t, t, t, t, plane, t, t, t, t, t, 0, 0)]


@pytest.mark.parametrize("prefix,roles,buffer", [
    (_INDEXER, (("wk", 64), ("weights_proj", 32)), "tessera_indexer_weights"),
    (_MLA, (("kv_b_proj", 64),), "tessera_projection_weight")], ids=["indexer", "mla"])
@pytest.mark.parametrize("prepared", [
    lambda device: types.SimpleNamespace(device=device), _cuda_roles], ids=["rdna", "cuda"])
def test_nvfp4_direct_weight_lands_on_the_prepared_roles_device(monkeypatch, prefix, roles, buffer,
                                                                 prepared):
    # The route promotes a host wire onto the device it prepares; meta stands in for it.
    target = torch.device("meta")
    layer, _ = _serve_nvfp4(monkeypatch, prefix, roles, prepared=prepared(target))
    assert getattr(layer, buffer).device == target


def test_nvfp4_direct_consumer_refuses_a_wire_without_its_role_by_name(monkeypatch):
    with pytest.raises(ValueError, match=f"^{_INDEXER}: .*'weights_proj'"):
        _serve_nvfp4(monkeypatch, _INDEXER, (("wk", 64), ("weights_proj", 32)),
                     wire_roles=(("wk", 64),))


@pytest.mark.parametrize("family,table_dtype,out_dtype", [
    ("value", torch.int16, torch.float32),
    ("e4m3", torch.uint8, torch.bfloat16),
    ("e4m3", torch.int16, torch.float32),
])
def test_projection_routes_window_weight_decodes_fused_dense_role(monkeypatch, family, table_dtype, out_dtype):
    """Direct consumers decode LANE_FUSED roles via FusedDenseWindowRole.__call__
    after Triton-only planes are retired (#2257)."""
    from tessera import routed_fused as rf
    from tessera.serving import projection_routes

    rows, cols = 32, 128
    role = rf.FusedDenseWindowRole(
        family=family, rows=rows, cols=cols,
        words=torch.zeros((1, 16), dtype=torch.int32),
        table16=torch.zeros((1, rf.TABLE_ENTRIES), dtype=table_dtype),
        init=torch.zeros((1, cols), dtype=torch.int32),
        has_init=torch.zeros((1,), dtype=torch.int32),
        wscale=torch.full((1, rows), 2.0, dtype=torch.float32),
        runs=torch.zeros((1, 8), dtype=torch.int32),
        bdesc=torch.zeros((1, cols // 32, rf.BDESC_INTS), dtype=torch.int32),
        tile_words=64 * cols, slot_words=8,
    )
    calls = []

    def fake_forward(arg, x, a_scale, out, counter, *, zeroed=False):
        calls.append((arg.library, tuple(x.shape), a_scale is not None, bool((arg.wscale == 1).all())))
        out.fill_(1.5)

    monkeypatch.setattr(rf, "dense_forward", fake_forward)
    got = projection_routes._window_weight(role, out_dtype)
    assert got.shape == (rows, cols) and got.dtype == out_dtype
    assert torch.equal(got, torch.full((rows, cols), 3.0, dtype=out_dtype))
    expected_lib = "e4m3mma" if table_dtype == torch.uint8 else family
    assert calls == [(expected_lib, (cols, cols), family == "e4m3", True)]
