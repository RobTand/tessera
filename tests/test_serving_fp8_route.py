"""The Tessera FP8 W8A8 dense serving route.

Exercised for real on a CUDA box with ``tessera`` importable: the container
parse, the packed-window decode, the reference-decoder cross-check at
preparation, the per-row ``scale_b``, ``torch._scaled_mm`` W8A8, both
residency modes, the compiled decode and the refusals.  The load-bearing
assertion is BYTE identity of the decoded pair with ``tessera.stock.
materialize_stock`` -- the tensors the compressed-tensors stock lane served
on vanilla vLLM -- so the numbers this route produces are, by construction,
the stock lane's served numbers.  STUBBED: vLLM's ``LinearMethodBase`` /
parameters, the per-token FP8 activation quantiser (an audited upstream op)
and the ABI attestation that would otherwise reach for the real vLLM operator
library.  vLLM loading this route owes a container run, as for every route.

Ported from Gridbook's ``test_tessera_fp8_lane.py``; the enable flag is gone
(the checkpoint selects the plugin) and the residency is the only flag left.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tessera.serving import fp8_route as route                       # noqa: E402
from tessera.serving import lane as serving_lane                     # noqa: E402
from tessera.serving import native_ops, telemetry                    # noqa: E402
from tessera.serving.lane import build_tessera_method  # noqa: E402
from tessera.serving.scheme import (                                 # noqa: E402
    MODE_RESIDENT, MODE_STREAMED, TESSERA_MODE_ENV, TESSERA_FP8, TESSERA_NVFP4, validate_tessera_scheme)
from serving_fp8_route_support import (
    requires_cuda, _scheme, _install_vllm_stubs, _LAST_A,
    _reference_fp8_quant, _Layer, _encode_module,
)


@pytest.fixture(autouse=True)
def _fresh_env(monkeypatch):
    from tessera.serving import compile_identity, e4m3_prefill, flags

    serving_lane.reset_for_tests()
    flags.reset_for_tests(e4m3_prefill.FLAG)
    compile_identity.reset_for_tests()
    monkeypatch.delenv(TESSERA_MODE_ENV, raising=False)
    yield
    serving_lane.reset_for_tests()
    flags.reset_for_tests(e4m3_prefill.FLAG)
    compile_identity.reset_for_tests()


# --- the scheme --------------------------------------------------------------

def test_fp8_scheme_normalises_and_refuses_the_other_routes_vocabulary():
    norm = validate_tessera_scheme(_scheme(roles=[["q_proj", 128], ["k_proj", 128]]), "t")
    assert norm["family"] == TESSERA_FP8 and norm["plane"] == "CHANNEL"
    assert norm["roles"] == [("q_proj", 128), ("k_proj", 128)]
    with pytest.raises(ValueError, match="scalar E4M3 grid"):
        validate_tessera_scheme(_scheme(grid="E2M1x2"), "t")
    with pytest.raises(ValueError, match="no FP8 tile"):
        validate_tessera_scheme(_scheme(plane="LUT"), "t")
    with pytest.raises(ValueError, match="K % 16"):
        validate_tessera_scheme(_scheme(columns=1000), "t")
    with pytest.raises(ValueError, match="no NVFP4 tile"):
        validate_tessera_scheme({**_scheme(), "family": TESSERA_NVFP4, "grid": "E2M1x2"}, "t")


def test_the_route_refuses_before_vllm_and_the_family_picks_the_route(monkeypatch):
    """FAMILY = ROUTE.  The checkpoint's fact, not the operator's: the only
    thing left for the operator to declare is the residency."""
    assert not hasattr(serving_lane, "TESSERA_FLAG")
    with pytest.raises(ValueError, match=TESSERA_MODE_ENV):
        build_tessera_method(_scheme(), "test.layer")
    serving_lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, "resident")
    with pytest.raises(ValueError, match="family must be one of"):
        build_tessera_method({**_scheme(), "family": "TESSERA_INT4"}, "test.layer")
    with pytest.raises(ValueError, match=f"serves {TESSERA_FP8}, not"):
        # A valid native WINDOW declaration must not select the FP8 owner.
        route.build_tessera_fp8_method({**_scheme(), "family": TESSERA_NVFP4, "grid": "E2M1x2",
                                        "plane": "LUT", "body": "WINDOW", "q256": 896},
                                       "test.layer", "resident")


def test_the_fp8_routes_decoder_is_pure_torch():
    """No CUDA extension at all on this route: the window decoder is torch."""
    assert route.ACTIVATION_CONTRACT == "fp8_per_token_dynamic"
    assert telemetry.DECODER_TORCH_WINDOW in telemetry.DECODERS


def _selected_module(expert, names=('gate', 'up')):
    from tessera.serving.window import prepare_window
    generator = torch.Generator().manual_seed(907 + expert)
    roles = []
    for position, name in enumerate(names):
        window = prepare_window(
            torch.randint(0, 4, (16, 8), generator=generator, dtype=torch.uint8),
            [2] * 8, 8, torch.randperm(256, generator=generator).to(torch.uint8), 'cpu')
        roles.append(route._Fp8Role(name, position * 16, 16, window))
    return route.PreparedTesseraFp8Module(
        roles, rows=len(names) * 16, columns=8,
        scale=torch.arange(len(names) * 16, dtype=torch.float32) + expert + 1,
        device=torch.device('cpu'))


def test_selected_expert_modules_preserve_distinct_roles_scales_and_id_order():
    modules = [_selected_module(expert) for expert in range(4)]
    batch = route.PreparedTesseraFp8Module.stack(modules)
    ids = torch.tensor([3, 0, 2, 3])
    expected = torch.stack([m.decode() for m in modules]).index_select(0, ids)
    assert torch.equal(batch.decode(ids, max_experts_per_chunk=2), expected)
    assert torch.equal(batch.row_scale(ids), torch.stack([m.row_scale() for m in modules]).index_select(0, ids))
    assert batch.role_names == ('gate', 'up')
    assert batch.decode(ids[:0], max_experts_per_chunk=2).shape == (0, 32, 8)
    first = batch.decode(ids, max_experts_per_chunk=1)
    second = batch.decode(ids, max_experts_per_chunk=4)
    assert first.data_ptr() != second.data_ptr()
    assert batch.resident_bytes() == batch.wire_bytes_resident() + 4 * 32 * 4
    modules[0]._PreparedTesseraFp8Module__scale.zero_()
    assert batch.row_scale(torch.tensor([0]))[0, 0].item() == 1


def test_selected_expert_modules_refuse_mixed_role_order_and_empty_stack():
    with pytest.raises(ValueError, match='at least one'):
        route.PreparedTesseraFp8Module.stack([])
    with pytest.raises(ValueError, match='roles'):
        route.PreparedTesseraFp8Module.stack([_selected_module(0), _selected_module(1, ('up', 'gate'))])


def test_concatenated_roles_share_packed_windows_and_preserve_scale_order():
    modules = [_selected_module(0, ('gate',)), _selected_module(1, ('up',))]
    combined = route.PreparedTesseraFp8Module.concatenate(modules)
    assert torch.equal(combined.decode(), torch.cat([m.decode() for m in modules]))
    assert torch.equal(combined.row_scale(), torch.cat([m.row_scale() for m in modules]))
    actual = combined._PreparedTesseraFp8Module__roles
    assert all(a.window is m._PreparedTesseraFp8Module__roles[0].window
               for a, m in zip(actual, modules))
    assert [r.row_offset for r in actual] == [0, 16]
    with pytest.raises(ValueError, match='at least one'):
        route.PreparedTesseraFp8Module.concatenate([])
    with pytest.raises(ValueError, match='distinct names'):
        route.PreparedTesseraFp8Module.concatenate([modules[0], modules[0]])


# --- the numerics ------------------------------------------------------------


_ATTESTED = []


def _drive(monkeypatch, mode, roles=(("weight", 256),), cols=1024, m=32, seed=0, q256=1024):
    # The residency is latched to the first value this process read, so a test
    # that drives both modes clears it here rather than only between tests.
    serving_lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, mode)
    _install_vllm_stubs(monkeypatch)
    monkeypatch.setattr(native_ops, "native_fp8_quant", _reference_fp8_quant)
    # With sys.modules['vllm'] stubbed, the real operator library is not
    # importable; record that the route ATTESTS the ABI rather than executing
    # an attestation the stub cannot satisfy.  See the report.
    _ATTESTED.clear()
    monkeypatch.setattr(native_ops, "require_native_fp8_quant",
                        lambda context: _ATTESTED.append(context))
    blob, scheme, weight, scale, ref_w = _encode_module(list(roles), cols=cols, seed=seed, q256=q256)
    method = build_tessera_method(scheme, "test.layer")
    assert type(method).__name__ == "TesseraFp8LinearMethod"
    layer = _Layer()
    rows = scheme["rows"]
    method.create_weights(layer, input_size_per_partition=cols, output_partition_sizes=[r for _, r in roles],
                          input_size=cols, output_size=rows, params_dtype=torch.bfloat16)
    layer.wire_bytes.data = torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone()
    layer.to(torch.device("cuda"))
    method.process_weights_after_loading(layer)
    x = torch.randn(m, cols, dtype=torch.bfloat16, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(seed))
    got = method.apply(layer, x)
    want = (_LAST_A["value"] @ ref_w.t()).to(torch.bfloat16)
    return got, want, layer, method, (weight, scale)


@requires_cuda
@pytest.mark.parametrize("mode", [MODE_RESIDENT, MODE_STREAMED])
def test_pair_is_the_stock_pair_byte_for_byte(monkeypatch, mode):
    """The retained reference pair IS ``materialize_stock``'s, the route's
    scale is beside it, and the packed native forward matches the stock
    product.

    The route no longer materialises a tile (``native_window`` holds packed
    bundles), so the byte-for-byte claim is made where it still has a subject:
    the RETAINED ``prepare_tessera_fp8_module`` preparation, which stays in the
    tree as the oracle.  The route's own claim is the forward parity at the
    end, against the stock pair's product.
    """
    from tessera.serving.scheme import parse_tessera_blob_for_scheme

    got, want, layer, method, (weight, scale) = _drive(monkeypatch, mode)
    blob, scheme, *_ = _encode_module([("weight", 256)], cols=1024)
    reference = route.prepare_tessera_fp8_module(
        parse_tessera_blob_for_scheme(blob, scheme, "t"), device="cuda")
    tile = reference.decode()
    assert torch.equal(tile, weight)
    assert torch.equal(reference.row_scale(), scale)
    assert torch.equal(layer.scale_b.reshape(-1), scale)
    assert layer.scale_b.dtype == torch.float32 and tuple(layer.scale_b.shape) == (1, weight.shape[0])
    assert layer.tessera_native is not None
    assert not hasattr(layer, "weight_fp8") and not hasattr(layer, "tessera_prepared")
    err = (got.float() - want.float()).abs().max().item()
    assert err / max(want.float().abs().max().item(), 1e-9) < 8e-3


@requires_cuda
def test_the_route_attests_the_native_a_side_abi(monkeypatch):
    _drive(monkeypatch, MODE_RESIDENT)
    # Two attestations of the same ABI, and both are the point: the prepared
    # bundle attests the quantizer it will accept bf16 through, and the route
    # attests the A side it actually runs, once each at load.
    assert len(_ATTESTED) == 2
    assert any("test.layer" in context for context in _ATTESTED)
    assert any("quantizer" in context for context in _ATTESTED)


@requires_cuda
def test_fused_roles_decode_into_row_slices_with_their_own_row_scales(monkeypatch):
    roles = (("q_proj", 256), ("k_proj", 128), ("v_proj", 128))
    got, want, layer, _m, (weight, scale) = _drive(monkeypatch, MODE_RESIDENT, roles=roles, seed=3)
    assert layer.tessera_roles == ("q_proj", "k_proj", "v_proj")
    assert layer.tessera_native is not None
    assert torch.equal(layer.scale_b.reshape(-1), scale)
    from tessera.serving.scheme import parse_tessera_blob_for_scheme

    blob, scheme, *_ = _encode_module(list(roles), cols=1024, seed=3)
    reference = route.prepare_tessera_fp8_module(
        parse_tessera_blob_for_scheme(blob, scheme, "t"), device="cuda")
    assert torch.equal(reference.decode(), weight)
    err = (got.float() - want.float()).abs().max().item()
    assert err / max(want.float().abs().max().item(), 1e-9) < 8e-3


@requires_cuda
def test_a_mixed_rate_schedule_decodes_through_the_group_permutation(monkeypatch):
    got, want, layer, _m, (weight, scale) = _drive(monkeypatch, MODE_STREAMED, cols=512, seed=4, q256=1000)
    from tessera.serving.scheme import parse_tessera_blob_for_scheme

    blob, scheme, *_ = _encode_module([("weight", 256)], cols=512, seed=4, q256=1000)
    reference = route.prepare_tessera_fp8_module(
        parse_tessera_blob_for_scheme(blob, scheme, "t"), device="cuda")
    assert torch.equal(reference.decode(), weight)
    assert len(set(layer.tessera_native.layout_facts()[0].rates)) > 1, "not a mixed schedule"


@requires_cuda
def test_the_two_modes_are_numerically_identical(monkeypatch):
    a, _w, _l, _m, _ = _drive(monkeypatch, MODE_RESIDENT, seed=7)
    b, _w2, _l2, _m2, _ = _drive(monkeypatch, MODE_STREAMED, seed=7)
    assert torch.equal(a, b)


@requires_cuda
def test_streamed_holds_the_packed_wire_and_no_resident_tile(monkeypatch):
    _g, _w, a, _m, _ = _drive(monkeypatch, MODE_STREAMED, roles=(("weight", 512),), cols=512)
    for name in ("wire_bytes", "weight_fp8", "decode_buf", "tessera_prepared", "tessera_gemv"):
        assert not hasattr(a, name), name
    native = a.tessera_native
    assert native is not None
    # The packed wire half (words + tables + the fp32 row scale), not the
    # 8-bit tile: a generous cap over the body's own bytes.
    assert native.packed_bytes() < 512 * 512 * 4.5 / 8 + 65536, native.packed_bytes()
    fingerprints = native.fingerprints()
    x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda")
    q, s = _reference_fp8_quant(x)
    p1, p2 = native.apply(q, s), native.apply(q, s)
    assert torch.equal(p1, p2) and p1.data_ptr() != p2.data_ptr()
    assert native.fingerprints() == fingerprints, "a forward changed the prepared weights"


@requires_cuda
@pytest.mark.parametrize("decode_once", [None, "0", "1"], ids=["default", "off", "experiment"])
def test_resident_drops_the_wire(monkeypatch, decode_once):
    from tessera.serving.e4m3_prefill import FLAG

    if decode_once is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, decode_once)
    _g, _w, r, _m, _ = _drive(monkeypatch, MODE_RESIDENT)
    assert not hasattr(r, "wire_bytes") and not hasattr(r, "weight_fp8")
    native = r.tessera_native
    assert native is not None
    # Preserve the packed budget and count the explicit decoded copy separately.
    decoded = native.decoded
    assert (decoded is not None) == (decode_once == "1")
    decoded_bytes = 0 if decoded is None else decoded.nbytes
    if decoded is not None:
        assert decoded_bytes == native.rows * native.columns + 4 * native.rows
    facts = native.layout_facts()[0]
    cap = facts.rows_p * facts.cols * 4.5 / 8 + 65536
    packed = native.packed_bytes() - decoded_bytes
    assert packed < cap, (packed, cap)


@requires_cuda
def test_streamed_decode_traces_under_torch_compile(monkeypatch):
    _g, _w, layer, _m, (weight, _s) = _drive(monkeypatch, MODE_STREAMED, cols=512, seed=9, q256=1000)
    native = layer.tessera_native
    assert native is not None
    x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda")
    q, s = _reference_fp8_quant(x)
    eager = native.apply(q, s)
    compiled = torch.compile(lambda a, b: native.apply(a, b), fullgraph=True)(q, s)
    assert torch.equal(compiled, eager)


@requires_cuda
def test_preparation_refuses_a_decoder_that_disagrees_with_the_reference(monkeypatch):
    import tessera.decode as tdecode
    from tessera.serving.scheme import parse_tessera_blob_for_scheme
    blob, scheme, *_ = _encode_module([("weight", 128)], cols=512)
    roles = parse_tessera_blob_for_scheme(blob, scheme, "t")
    real = tdecode.materialize_fp8

    def _wrong(unit, forest, code):
        b, s = real(unit, forest, code)
        b = b.clone(); b[0, 0] ^= 1
        return b, s

    monkeypatch.setattr(tdecode, "materialize_fp8", _wrong)
    with pytest.raises(RuntimeError, match="disagrees with tessera.decode.materialize_fp8 on 1 of"):
        route.prepare_tessera_fp8_module(roles, device="cuda")


@requires_cuda
def test_scheme_and_blob_must_agree(monkeypatch):
    from tessera.serving.scheme import parse_tessera_blob_for_scheme
    blob, scheme, *_ = _encode_module([("weight", 128)], cols=512)
    from tessera.serving.scheme import parse_compact_blob_for_scheme

    parse_tessera_blob_for_scheme(blob, scheme, "t")
    parse_compact_blob_for_scheme(blob, scheme, "t", device="cuda")
    with pytest.raises(ValueError, match="sidecar scheme declares"):
        parse_tessera_blob_for_scheme(blob, {**scheme, "q256": 896}, "t")
    with pytest.raises(ValueError, match="sidecar scheme declares"):
        parse_compact_blob_for_scheme(blob, {**scheme, "q256": 896}, "t", device="cuda")
    with pytest.raises(ValueError, match="TESSERA_FP8 serves WINDOW bodies"):
        parse_tessera_blob_for_scheme(blob, {**scheme, "body": "TCQ"}, "t")
    with pytest.raises(ValueError, match="TESSERA_FP8 serves WINDOW bodies"):
        parse_compact_blob_for_scheme(blob, {**scheme, "body": "TCQ"}, "t", device="cuda")


@requires_cuda
@pytest.mark.parametrize("fused_lane", [True, False], ids=["fused", "triton"])
def test_route_record_names_the_family_mode_contract_and_decoder(monkeypatch, fused_lane):
    """The record names the launch the module's lane ran.  Since contract v43 a
    module the fused window kernel reads (these 256 rows) takes its dense
    identity; ``TESSERA_DENSE_FUSED=0`` keeps the Triton window GEMM."""
    from tessera.serving.telemetry import read_route
    from tessera.routed_fused import ENV_TOGGLE_DENSE
    monkeypatch.setenv(ENV_TOGGLE_DENSE, "1" if fused_lane else "0")
    _g, _w, layer, _m, _ = _drive(monkeypatch, MODE_STREAMED)
    from tessera.serving.scheme import FUSED_WINDOW_DENSE_SYMBOL, WINDOW_GEMM_SYMBOL

    rec = read_route(layer)
    assert rec is not None and rec["policy"] == f"{TESSERA_FP8}:streamed" and rec["state"] == "served"
    assert rec["contract"] == route.ACTIVATION_CONTRACT == "fp8_per_token_dynamic"
    # The packed native GEMM, in both residencies and at every M: the tile is
    # never materialised, so the record names the op that ran and the decoder
    # that ran it.
    assert (rec["symbol"], rec["decoder"]) == layer.tessera_native.launch_pair
    assert rec["decoder"] == layer.tessera_decoder
    if fused_lane:
        assert rec["symbol"] == FUSED_WINDOW_DENSE_SYMBOL == "tessera::fused_window_dense"
        assert (rec["symbol"], rec["decoder"]) in (route.DENSE_FUSED_LAUNCH, route.DENSE_FUSED_MMA_E4M3_LAUNCH)
    else:
        assert rec["symbol"] == WINDOW_GEMM_SYMBOL == "tessera::window_gemm_dense"
        assert rec["decoder"] == (telemetry.DECODER_NATIVE_WINDOW_GEMM_F16 if torch.cuda.get_device_capability() < (8, 9)
                                  else telemetry.DECODER_NATIVE_WINDOW_GEMM)
    assert rec["decoder"] in telemetry.DECODERS


def test_rdna_triton_fallback_refuses_decode_once(monkeypatch):
    """On RDNA, even a one-term FP8 Triton fallback refuses TESSERA_E4M3_DECODE_ONCE=1."""
    from types import SimpleNamespace

    from tessera.serving import compile_identity, e4m3_prefill, flags, native_ops, rdna_target
    from tessera.serving.native_window import PreparedDenseNativeModule

    compile_identity.reset_for_tests()
    flags.reset_for_tests(e4m3_prefill.FLAG)
    try:
        _install_vllm_stubs(monkeypatch)
        monkeypatch.setenv(e4m3_prefill.FLAG, "1")
        bundle = SimpleNamespace(
            rows=128, cols=128, device=torch.device("cpu"), family="e4m3",
            scale=torch.ones(128, dtype=torch.float32))
        native = PreparedDenseNativeModule(
            [SimpleNamespace(name="weight", rows=bundle.rows, bundle=bundle)],
            rows=bundle.rows, columns=bundle.cols, device=bundle.device, family=bundle.family,
            lane="triton", fused_roles=None)
        monkeypatch.setattr(route, "parse_compact_blob_for_scheme", lambda *a, **k: ())
        monkeypatch.setattr(route, "prepare_dense_native_module", lambda *a, **k: native)
        monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *a: None)
        decoded_roles = []
        monkeypatch.setattr(
            e4m3_prefill, "_decode_role",
            lambda unit, chunk: decoded_roles.append(unit) or torch.zeros(unit.rows, unit.cols, dtype=torch.float8_e4m3fn))
        config = SimpleNamespace(
            additional_config={},
            compilation_config=SimpleNamespace(mode=SimpleNamespace(name="NONE")))
        compile_identity.declare_compile_identity_in(config, serve_mode=MODE_RESIDENT)
        monkeypatch.setattr(compile_identity, "_current_vllm_config", lambda: None)
        method = route.build_tessera_fp8_method(_scheme(rows=bundle.rows, columns=bundle.cols), "test.layer", MODE_RESIDENT)

        class Layer(torch.nn.Module):
            tp_rank, tp_size = 0, 1

        layer = Layer()
        method.create_weights(layer, input_size_per_partition=bundle.cols,
                              output_partition_sizes=[bundle.rows], input_size=bundle.cols,
                              output_size=bundle.rows, params_dtype=torch.bfloat16)
        layer.wire_bytes.data.zero_()
        monkeypatch.setattr(rdna_target, "is_rdna_device", lambda _dev: True)
        with pytest.raises(RuntimeError, match=f"{e4m3_prefill.FLAG}=1 is not supported on RDNA"):
            method.process_weights_after_loading(layer)
        assert decoded_roles == [] and native.decoded is None
        with pytest.raises(ValueError, match="not supported on RDNA"):
            native.attach_decoded(e4m3_prefill.decode_e4m3(native))
    finally:
        compile_identity.reset_for_tests()
        flags.reset_for_tests(e4m3_prefill.FLAG)


def test_fused_compile_identity_tracks_the_prepared_operands(monkeypatch):
    from types import SimpleNamespace
    from tessera.serving import compile_identity, flags, e4m3_prefill

    _install_vllm_stubs(monkeypatch)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *a: None)
    monkeypatch.setattr(route, "parse_compact_blob_for_scheme", lambda *a, **k: ())
    monkeypatch.delenv(e4m3_prefill.FLAG, raising=False)
    flags.reset_for_tests(e4m3_prefill.FLAG)

    def identity(library, dtype, platform):
        cfg = SimpleNamespace(additional_config={})
        compile_identity.declare_compile_identity_in(cfg, serve_mode=MODE_RESIDENT)
        monkeypatch.setattr(telemetry, "_PLATFORM", platform)
        pair = route.DENSE_FUSED_MMA_E4M3_LAUNCH if library == "e4m3mma" else route.DENSE_FUSED_LAUNCH
        role = SimpleNamespace(table16=torch.empty(1, dtype=dtype))
        native = SimpleNamespace(launch_pair=pair, symbol=pair[0], decoder=pair[1], decoded=None,
                                 lane="fused", lane_reason=None, role_names=("weight",), fused_roles=(role,),
                                 row_scale=lambda: torch.ones(256), device=torch.device("cpu"))
        monkeypatch.setattr(route, "prepare_dense_native_module", lambda *a, **k: native)
        method = route.build_tessera_fp8_method(_scheme(), "test.layer", MODE_RESIDENT)
        layer = _Layer()
        method.create_weights(layer, 1024, [256], 1024, 256, torch.bfloat16)
        method.process_weights_after_loading(layer)
        return cfg.additional_config

    a = identity("e4m3mma", torch.uint8, "sm_121")
    assert a != identity("e4m3", torch.int16, "sm_121")
    assert a != identity("e4m3mma", torch.uint8, "sm_120")


def test_mx_dense_platform_intersection():
    from tessera.metadata import FP8_ACTIVATION_CONTRACT

    s = _scheme(plane="MX", roles=[["gate_proj", 128], ["up_proj", 128]])
    for platform in (None, "sm_100", "sm_120", "sm_121"):
        declared = validate_tessera_scheme(dict(s, scale_group_k=[32, 64]), "x", platform=platform)
        assert declared["plane"] == "MX" and declared["role_scale_group_k"] == [32, 64]
    for platform in ("sm_89", "sm_90", "gfx1201", "M5", "metal"):
        for k in (128, 256):
            d = validate_tessera_scheme(dict(s, scale_group_k=k), "x", platform=platform)
            assert d["role_scale_group_k"] == [k, k]
        for k in (32, 64):
            with pytest.raises(ValueError, match="scale_group_k"):
                validate_tessera_scheme(dict(s, scale_group_k=[128, k]), "x", platform=platform)
    for platform in ("sm_80", "sm_86", "gfx1151", "sm_999"):
        with pytest.raises(ValueError, match="MX"):
            validate_tessera_scheme(dict(s, scale_group_k=256), "x", platform=platform)
    for bad in (None, True, 128., 16, [128], [128, 16], "128"):
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_tessera_scheme(dict(s, scale_group_k=bad), "x")
    for bad in (s, _scheme(scale_group_k=128), dict(s, columns=192, scale_group_k=128)):
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_tessera_scheme(bad, "x")
    portable = dict(s, activation_operators=dict.fromkeys(("sm_121", "gfx1201"), FP8_ACTIVATION_CONTRACT))
    validate_tessera_scheme(dict(portable, scale_group_k=128), "x", platform="sm_121")
    with pytest.raises(ValueError, match="scale_group_k"):
        validate_tessera_scheme(dict(portable, scale_group_k=32), "x", platform="sm_121")


def test_mx_compact_role_cuts_and_binding(monkeypatch):
    from dataclasses import replace

    from tessera.alphabet import E4M3_GRID
    from tessera.compact_prep import prepare_window_compact
    from tessera.errors import GrammarError
    from tessera.export import encode_linear_planes
    from tessera.fused_frame import pack_fused
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.serving.native_window import prepare_dense_native_module
    from tessera.serving.scheme import parse_compact_blob_for_scheme
    from tessera.serving.sharding import plan_shard

    weight = torch.randn(32, 512, generator=torch.Generator().manual_seed(3147))
    axis = WindowUnitAxis(2, ("weight",), family="e4m3")
    for i, k in enumerate((None, 128)):
        encoded, unit, _ = encode_linear_planes(weight, name="x.weight", grid=E4M3_GRID, q256=1024,
                                                scale_group_k=k, scale_refit=0)
        blob = pack_fused([("weight", 32, encoded.blob)])
        s = _scheme(rows=32, columns=512, wire_bytes=len(blob))
        if k:
            s.update(plane="MX", scale_group_k=k)
        roles = parse_compact_blob_for_scheme(blob, s, "x", device="cpu")
        wire = roles[0][1]
        full = prepare_window_compact(wire, device="cpu")
        if not k:
            legacy, _, _ = encode_linear_planes(weight, name="x.weight", grid=E4M3_GRID, q256=1024, scale_refit=0)
            assert encoded.blob == legacy.blob
            axis.put("weight", i, full)
            continue
        assert full.scale.numel() == 0 and full.scale_group_k == k
        assert torch.equal(full.mx_scale, unit.scale_base.reshape(32, 4))
        cut = prepare_window_compact(wire, rows=(16, 32), cols=(256, 512), device="cpu")
        assert torch.equal(cut.mx_scale, full.mx_scale[16:, 2:])
        assert cut.mx_scale.untyped_storage().nbytes() == 32
        with pytest.raises(GrammarError):
            prepare_window_compact(wire, cols=(64, 320), device="cpu")
        with pytest.raises(GrammarError):
            prepare_window_compact(wire, family="value", device="cpu")
        for kwargs in (dict(scale_group_k=16), dict(scale=torch.ones(32)), dict(mx_scale=full.mx_scale.int()),
                       dict(mx_scale=full.mx_scale[:, :2]), dict(mx_scale=None)):
            with pytest.raises(GrammarError):
                replace(full, **kwargs)
        with pytest.raises(GrammarError):
            axis.put("weight", i, full)
        with pytest.raises(ValueError, match="group_weights.*scale_group_k"):
            parse_compact_blob_for_scheme(blob, dict(s, scale_group_k=256), "x", device="cpu")
        plan = plan_shard("x", roles=s["roles"], columns=512, in_size=256, out_partitions=[32],
                          tp_rank=1, tp_size=2, input_size=512, output_size=32)
        # MX requires the fused CUDA lane: a CPU role refuses by name instead of keeping Triton.
        # The one-term bundle attests vLLM's quantizer first, which a host without vLLM lacks.
        monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *a: None)
        with pytest.raises(ValueError, match="x: E4M3 MX refuses role 'weight'.*CUDA"):
            prepare_dense_native_module(roles, plan, family=TESSERA_FP8, device="cpu")


def test_mx_dense_route_holds_no_row_scale_and_refuses_decode_once(monkeypatch):
    """An MX module keeps its UE8M0 blocks in its prepared roles. The route registers no FP32
    ``scale_b``, which the price does not charge, and refuses the decode-once prefill (#3147)."""
    from types import SimpleNamespace

    from tessera.errors import GrammarError
    from tessera.serving import backend, e4m3_prefill, flags

    def block_scales_only():
        raise GrammarError("an E4M3 MX module has UE8M0 block scales, not an FP32 row scale")

    pair = route.DENSE_LAUNCH
    prepared = SimpleNamespace(launch_pair=pair, symbol=pair[0], decoder=pair[1], decoded=None, lane="resident",
                               lane_reason=None, role_names=("weight",), row_scale=block_scales_only)
    _install_vllm_stubs(monkeypatch)
    monkeypatch.setattr(route, "parse_compact_blob_for_scheme", lambda *a, **k: ())
    monkeypatch.setattr(route, "prepare_dense_native_module", lambda *a, **k: prepared)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *a: None)
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **k: "sm_121")
    # The route record latches the platform; restore it so later tests read their own device.
    monkeypatch.setattr(telemetry, "_PLATFORM", "sm_121")
    for decode_once in ("0", "1"):
        flags.reset_for_tests(e4m3_prefill.FLAG)
        monkeypatch.setenv(e4m3_prefill.FLAG, decode_once)
        method = route.build_tessera_fp8_method(_scheme(plane="MX", scale_group_k=128), "mx", MODE_RESIDENT)
        layer = _Layer()
        method.create_weights(layer, 1024, [256], 1024, 256, torch.bfloat16)
        if decode_once == "1":
            with pytest.raises(RuntimeError, match="mx: TESSERA_E4M3_DECODE_ONCE=1 is not supported with E4M3 MX"):
                method.process_weights_after_loading(layer)
        else:
            method.process_weights_after_loading(layer)
            assert layer.tessera_native is prepared and not hasattr(layer, "scale_b")


def pack_mx(blobs):
    from tessera.fused import pack_fused

    return pack_fused(blobs)


def _live_mx_route(monkeypatch, roles, cols, k, contract, gen):
    """Real MX wires whose blocks step two binades along each row, loaded into the FP8 route on cuda:0."""
    from tessera.alphabet import E4M3_GRID
    from tessera.export import encode_linear

    step = 2.0 ** (2 * (torch.arange(cols) // k))
    blobs = [(n, r, encode_linear(torch.randn(r, cols, generator=gen) * 0.002 * step, name=n, grid=E4M3_GRID,
                                  q256=1024, scale_group_k=k, scale_refit=0, verify=False).blob) for n, r in roles]
    blob = pack_mx(blobs)
    scheme = _scheme(rows=sum(r for _, r in roles), columns=cols, wire_bytes=len(blob),
                     roles=[[n, r] for n, r in roles], plane="MX", scale_group_k=k, activation_contract=contract)
    _install_vllm_stubs(monkeypatch)
    monkeypatch.setattr(route, "install_short_conv_profile_output", lambda: None)
    monkeypatch.setenv(TESSERA_MODE_ENV, MODE_RESIDENT)
    method = build_tessera_method(scheme, "live.mx")
    layer = _Layer()
    method.create_weights(layer, input_size_per_partition=cols, output_partition_sizes=[r for _, r in roles],
                          input_size=cols, output_size=scheme["rows"], params_dtype=torch.bfloat16)
    layer.wire_bytes.data = torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone()
    layer.to(torch.device("cuda:0"))
    return blobs, scheme, method, layer


def _live_gfx1201():
    from tessera.serving.backend import probed_platform_token

    if not (torch.cuda.is_available() and torch.version.hip) or \
            probed_platform_token(torch.device("cuda:0"), torch) != "gfx1201":
        pytest.skip("requires a live ROCm gfx1201 device, the RDNA MX tier")


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
@pytest.mark.parametrize("k", [128, 256])
def test_live_rdna_mx_dense_matches_the_decoded_weight(monkeypatch, k, two_term):
    """gfx1201 serves an E4M3 MX dense module from its wire at the decoded weight (#3147).

    The bound comes from the dtypes: one BF16 rounding of the output (2^-8 of the result) and FP32
    accumulation of ``cols`` exact E4M3 products (``cols * 2^-24`` of their absolute sum)."""
    _live_gfx1201()
    from tessera import rdna_quant
    from tessera.metadata import FP8_T2
    from tessera.planes import PlaneKind
    from tessera.rdna_regdirect_launch import LANE_RDNA_REGDIRECT
    from tessera.resident_pricing import rdna_dense_resident_bytes
    from tessera.serving.residency import resident_storage_bytes
    from tessera.unit_artifact import read_unit_artifact

    roles, cols = [("gate_proj", 128), ("up_proj", 64)], 512
    gen = torch.Generator().manual_seed(3147 + k)
    contract = FP8_T2 if two_term else route.ACTIVATION_CONTRACT
    blobs, scheme, method, layer = _live_mx_route(monkeypatch, roles, cols, k, contract, gen)
    wires = [wire for _, wire in route.parse_compact_blob_for_scheme(pack_mx(blobs), scheme, "live", device="cpu")]
    # Each row steps two binades per block, so a wrong block index cannot pass the bound below.
    for wire in wires:
        plane = torch.frombuffer(bytearray(wire.metadata.chunks[PlaneKind.SCALE_BASE]), dtype=torch.uint8)
        assert bool((plane.reshape(wire.metadata.rows, -1).diff(dim=1) > 0).all())
    method.process_weights_after_loading(layer)
    native = layer.tessera_native
    assert native.lane == LANE_RDNA_REGDIRECT and native.is_mx and not hasattr(layer, "scale_b")
    # An MX route holds no FP32 row scale beside the stacks, so the stacks are the whole price.
    layouts = [dict(rows=r, cols=cols, rates=tuple(wire.metadata.rates), window_bits=14, tile_rows=64,
                    scale_group_k=k) for (_, r), wire in zip(roles, wires)]
    assert resident_storage_bytes(method.resident_tensors(layer)) == rdna_dense_resident_bytes(
        TESSERA_FP8, 192, cols, layouts, backend="gfx1201", activation_contract=contract)

    weight = torch.cat([read_unit_artifact(b).double() for _, _, b in blobs])
    x = torch.randn(8, cols, generator=gen).bfloat16().to(torch.device("cuda:0"))
    got = method.apply(layer, x)
    terms = (rdna_quant.e4m3_per_row_unfloored_t2(x) if two_term else rdna_quant.fp8_per_token_dynamic(x))
    terms = [(q.cpu().float().double(), s.cpu().double().reshape(-1, 1)) for q, s in zip(terms[::2], terms[1::2])]
    want = sum((q * s) @ weight.T for q, s in terms)
    mass = sum((q * s).abs() @ weight.abs().T for q, s in terms)
    assert bool(((got.cpu().double() - want).abs() <= 2**-8 * want.abs() + cols * 2**-24 * mass).all())
    # Batch invariance (#1864): one token alone reads the bits it reads inside a batch.
    assert torch.equal(method.apply(layer, x[:1]), got[:1])


def test_live_rdna_mx_dense_refuses_k64(monkeypatch):
    """gfx1201 reads MX blocks of 128 or 256 columns: a K64 wire refuses by width when the route loads it."""
    _live_gfx1201()
    _, _, method, layer = _live_mx_route(monkeypatch, [("weight", 64)], 512, 64, route.ACTIVATION_CONTRACT,
                                         torch.Generator().manual_seed(3164))
    with pytest.raises(ValueError, match=r"scale_group_k must be in \(128, 256\).*got 64"):
        method.process_weights_after_loading(layer)
