"""The current packed FP8 route and the retained window-GEMV reference operator.

The serve prepares ``tessera_native`` and dispatches ONE launch per module at
every M and in both residencies -- the Triton window GEMM, or since contract
v43 the fused window kernel's dense identity where the module's wire admits
it (``route.DENSE_LAUNCHES``; the default shape here, q256 1024 with rows a
multiple of 128, takes the fused lane).  It no longer creates a GEMV holder
or a materialized weight fallback. Precision tests for the retained GEMV operator
prepare that holder explicitly from the wire, independently of the serve.
They retain the original byte-identity, fp32-order and activation-scale bars.

STUBBED like its sibling: vLLM's ``LinearMethodBase`` / parameters, the
per-token FP8 activation quantiser and the ABI attestation.
"""
from __future__ import annotations

import sys
import types

import pytest

from tessera.serving.scheme import WINDOW_GEMM_SYMBOL

torch = pytest.importorskip("torch")

from tessera.serving import fp8_route as route                       # noqa: E402
from tessera.serving import fp8_gemv                                 # noqa: E402
from tessera.serving import lane as serving_lane                     # noqa: E402
from tessera.serving import native_ops, scheme, telemetry            # noqa: E402
from tessera.serving.lane import build_tessera_method  # noqa: E402
from tessera.serving.scheme import (                                # noqa: E402
    MODE_RESIDENT, MODE_STREAMED, TESSERA_MODE_ENV, TESSERA_FP8, parse_tessera_blob_for_scheme,
)

CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def _fresh_env(monkeypatch):
    serving_lane.reset_for_tests()
    monkeypatch.delenv(TESSERA_MODE_ENV, raising=False)
    yield
    serving_lane.reset_for_tests()


def _scheme(rows=256, columns=1024, roles=None, **over):
    s = {"family": TESSERA_FP8, "grid": "E4M3", "body": "WINDOW", "plane": "CHANNEL", "q256": 1024,
         "rows": rows, "columns": columns, "wire_bytes": 4096,
         "roles": roles if roles is not None else [["weight", rows]]}
    s.update(over)
    return s


def _install_vllm_stubs(monkeypatch):
    class _LinearMethodBase:
        pass

    def _param(data, **_kw):
        return torch.nn.Parameter(data, requires_grad=False)

    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.__dict__["LinearMethodBase"] = _LinearMethodBase
    parameter = types.ModuleType("vllm.model_executor.parameter")
    parameter.__dict__.update(ModelWeightParameter=_param, BasevLLMParameter=_param)
    for name, mod in (("vllm", types.ModuleType("vllm")),
                      ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
                      ("vllm.model_executor.layers", types.ModuleType("vllm.model_executor.layers")),
                      ("vllm.model_executor.layers.linear", linear),
                      ("vllm.model_executor.parameter", parameter)):
        monkeypatch.setitem(sys.modules, name, mod)


_LAST_A = {}
_ATTESTED = []
FP8_MAX = 448.0


def _reference_fp8_quant(x):
    xf = x.float()
    amax = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / FP8_MAX
    q = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    _LAST_A["value"] = q.float() * scale
    return q, scale.contiguous()


class _Layer(torch.nn.Module):
    """A vLLM ``LinearBase`` stand-in on one rank: the layer's OWN TP
    coordinates, which every ``LinearBase`` sets before ``create_weights``
    and the shard plan reads (tessera#303)."""

    tp_rank, tp_size = 0, 1


def _tessera():
    return (pytest.importorskip("tessera.fused"), pytest.importorskip("tessera.export"),
            pytest.importorskip("tessera.stock"), pytest.importorskip("tessera.alphabet"))


def _encode_module(roles, cols=1024, q256=1024, seed=0):
    fused, export, stock, alphabet = _tessera()
    torch.manual_seed(seed)
    tensors, blobs = {}, []
    for i, (name, rows) in enumerate(roles):
        w = (torch.randn(rows, cols, device="cuda") * 0.02)
        w[: rows // 8] *= 2.0 ** (i + 1)
        exported, unit, forests = export.encode_linear_planes(
            w.contiguous(), grid=alphabet.E4M3_GRID, q256=q256, name=name, verify=False)
        tensors[name] = stock.materialize_stock(unit, forests, export.DEFAULT_CODE)
        blobs.append((name, rows, exported.blob))
    blob = fused.pack_fused(blobs)
    scheme = _scheme(rows=sum(r for _, r in roles), columns=cols, wire_bytes=len(blob),
                     roles=[[n, r] for n, r in roles], q256=q256)
    weight = torch.cat([tensors[n]["weight"].view(torch.uint8) for n, _ in roles])
    scale = torch.cat([tensors[n]["weight_scale"].reshape(-1) for n, _ in roles])
    ref_w = torch.cat([stock.stock_dequant(tensors[n]) for n, _ in roles])
    return blob, scheme, weight, scale, ref_w


def _drive(monkeypatch, mode, roles=(("weight", 256),), cols=1024, m=32, seed=0,
           q256=1024, *, with_gemv_reference=False):
    serving_lane.reset_for_tests()
    monkeypatch.setenv(TESSERA_MODE_ENV, mode)
    _install_vllm_stubs(monkeypatch)
    monkeypatch.setattr(native_ops, "native_fp8_quant", _reference_fp8_quant)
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
    if with_gemv_reference:
        # Test-owned reference state, never an attribute the serving route sets.
        parsed = parse_tessera_blob_for_scheme(blob, scheme, "test.reference")
        layer.reference_gemv = fp8_gemv.prepare_fp8_gemv(
            parsed, device="cuda", expected=(weight, scale))
    method.process_weights_after_loading(layer)
    x = torch.randn(m, cols, dtype=torch.bfloat16, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(seed))
    got = method.apply(layer, x)
    want = (_LAST_A["value"] @ ref_w.t()).to(torch.bfloat16)
    return got, want, layer, method, (weight, scale)


def _fp32_bound(w_f32, scale_f32, x_bf16):
    """The kernel lane's own accumulation bound: ``2K * 2^-23 * sum_j |w_ij x_j|``."""
    K = x_bf16.shape[1]
    mag = (w_f32 * scale_f32[:, None]).abs().double() @ x_bf16.abs().double().t()
    return (2 * K * 2.0 ** -23) * mag.t() + 1e-30


def _bf16_tol(bound, ref):
    """The fp32 bound plus one bf16 rounding of the reference: two fp32 sums
    within the bound round to bf16 values at most one ulp apart (the straddle),
    the same tolerance the kernel lane's own seam test holds."""
    return 2 * bound + 2.0 ** -7 * ref.abs()


# --- the wiring --------------------------------------------------------------

@requires_cuda
def test_streamed_prepares_native_without_materialized_planes(monkeypatch):
    """The served state is the packed native bundle, not either retired holder."""
    _g, _w, layer, _m, (_weight, scale) = _drive(monkeypatch, MODE_STREAMED)
    assert layer.tessera_native is not None
    for name in ("tessera_gemv", "tessera_prepared", "weight_fp8", "wire_bytes"):
        assert not hasattr(layer, name)
    assert torch.equal(layer.scale_b.reshape(-1), scale.to(layer.scale_b.device))


@requires_cuda
def test_resident_also_holds_only_the_packed_native_bundle(monkeypatch):
    _g, _w, layer, _m, _ = _drive(monkeypatch, MODE_RESIDENT)
    assert layer.tessera_native is not None
    for name in ("tessera_gemv", "tessera_prepared", "weight_fp8", "wire_bytes"):
        assert not hasattr(layer, name)


@requires_cuda
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8])
def test_decode_regime_serves_the_native_window_gemm(monkeypatch, m):
    """Decode keeps the same activation/numerical bar on the current launch."""
    from tessera.serving.telemetry import read_route
    got, want, layer, _m, _ = _drive(monkeypatch, MODE_STREAMED, m=m, seed=11)
    rec = read_route(layer)
    assert rec is not None
    assert (rec["symbol"], rec["decoder"]) == layer.tessera_native.launch_pair
    assert (rec["symbol"], rec["decoder"]) in route.DENSE_LAUNCHES
    assert rec["contract"] == route.ACTIVATION_CONTRACT == "fp8_per_token_dynamic"
    assert rec["state"] == "served"
    err = (got.float() - want.float()).abs().max().item()
    assert err / max(want.float().abs().max().item(), 1e-9) < 8e-3


@requires_cuda
@pytest.mark.parametrize("m", [9, 32, 64])
def test_prefill_keeps_the_native_window_path(monkeypatch, m):
    """Prefill runs the same packed launch, with no materialized fallback."""
    from tessera.serving.telemetry import read_route
    got, want, layer, _m, _ = _drive(monkeypatch, MODE_STREAMED, m=m, seed=12)
    rec = read_route(layer)
    assert rec is not None
    assert (rec["symbol"], rec["decoder"]) == layer.tessera_native.launch_pair
    assert (rec["symbol"], rec["decoder"]) in route.DENSE_LAUNCHES
    assert rec["state"] == "served"
    err = (got.float() - want.float()).abs().max().item()
    assert err / max(want.float().abs().max().item(), 1e-9) < 8e-3


@requires_cuda
@pytest.mark.parametrize("m", [1, 4])
def test_gemv_and_materialised_agree_within_fp32_summation_order(monkeypatch, m):
    """Same weights (their DECODED BYTES bit-exact) and the same A codes.

    The tolerance below is a bf16 ulp of the output, which is far wider than
    what separates two fp32 summation orders -- so the *sharp* statement is
    the second assertion: the two arms' bf16 outputs must be bit-identical on
    the large majority of elements.  A per-element fp32 disagreement d shows up
    as a differing bf16 word with probability about d / ulp, so the #110 fold
    (1.6e-03 relative rms, against a bf16 relative ulp of 2^-7 at the bottom of
    a binade and 2^-8 at the top) put the arms roughly a third apart -- measured
    58-78% identical at the four M -- and summation order alone leaves them
    100.00% identical (``gemv_a_side_precision.py``).
    The 90% bar sits between those without pinning a floor this test has not
    measured -- ``experiments/gemv_a_side_precision.py`` is what measures it.
    ``m=1`` is the served shape (#110's decode regime is every-position M=1)
    and was the shape no test compared.
    """
    _g, _w, layer, _m, (weight, scale) = _drive(
        monkeypatch, MODE_STREAMED, m=m, seed=13, with_gemv_reference=True)
    holder = layer.reference_gemv
    g = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn(m, layer.tessera_columns, device="cuda", generator=g).bfloat16()
    a_q, a_scale = _reference_fp8_quant(x.contiguous())
    y_gemv = fp8_gemv.streamed_apply(a_q, a_scale, layer.scale_b, *holder.op_args())
    b = weight.view(torch.float8_e4m3fn)
    y_mm = torch._scaled_mm(a_q, b.t(), scale_a=a_scale, scale_b=layer.scale_b,
                            out_dtype=torch.bfloat16)
    w = weight.view(torch.float8_e4m3fn).float()
    bound = _fp32_bound(w, scale.float().cuda(), x)
    tol = _bf16_tol(bound, y_mm.double())
    assert bool((((y_gemv.float() - y_mm.float()).abs()) <= tol).all())
    same = (y_gemv.view(torch.int16) == y_mm.view(torch.int16)).double().mean().item()
    assert same >= 0.90, f"only {same:.4%} of bf16 outputs match the fallback's bit for bit"


@requires_cuda
@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_the_lane_multiplies_the_codes_and_scales_the_output_not_the_operand(monkeypatch, m):
    """#110: ``a_scale`` belongs on the fp32 output, never folded into bf16.

    An E4M3 code is exact in bf16 (four significant bits;
    ``test_every_legal_e4m3_byte_is_exact_in_bf16``).  ``code * a_scale`` is
    NOT -- the fp32 scale carries twenty-four significant bits and bf16 keeps
    eight -- so folding costs one bf16 rounding on every activation element:
    1.6e-03 relative rms, bounded by 2^-8, and about 10 000x the 1.7e-07 fp32
    reduction error this reference operator's receipts claim as its only error.
    The retained value-family GEMV tests hold the corresponding epilogue rule
    for weights; the current dense BF16 serve instead deliberately folds them.
    Here the activation side is priced against an fp64 reference
    of the product both arms claim to compute.
    """
    _g, _w, layer, _m, (weight, scale) = _drive(
        monkeypatch, MODE_STREAMED, m=m, seed=17, with_gemv_reference=True)
    holder = layer.reference_gemv
    tensors, meta, _rows, _cols = holder.op_args()
    g = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(m, layer.tessera_columns, device="cuda", generator=g).bfloat16()
    a_q, a_scale = _reference_fp8_quant(x.contiguous())
    w64 = weight.view(torch.float8_e4m3fn).float().double()
    ref = (a_q.float().double() * a_scale.double()) @ (w64 * scale.double().cuda()[:, None]).t()

    served = fp8_gemv._gemv_path(a_q.float().to(torch.bfloat16), tensors, meta) * a_scale
    folded = fp8_gemv._gemv_path((a_q.float() * a_scale).to(torch.bfloat16), tensors, meta)

    def relerr(y):
        return float((y.double() - ref).norm() / ref.norm())

    kept, lost = relerr(served), relerr(folded)
    # Deliberately a RATIO and not a floor: the lane's own fp32 reduction error
    # is a number this repo has not measured (that is what
    # ``experiments/gemv_a_side_precision.py`` exists for), so a threshold on
    # ``kept`` alone would be a constant from intuition.  The fold is 1.6e-03
    # relative rms by the analytic leg of that script; 3x separation holds for
    # any reduction error below a third of it.
    assert lost > 3 * kept, (
        f"folding a_scale into the bf16 operand reads {lost:.3e} against {kept:.3e}: the two "
        "arithmetics are no longer separable here, so either the fold came back or the lane's "
        "reduction error grew to meet it -- both want the precision experiment run")


@requires_cuda
def test_optional_gemv_extension_is_not_needed_by_dense_dispatch(monkeypatch):
    """A missing reference GEMV extension cannot select an obsolete serve path."""
    from tessera import kernel_window_gemv
    from tessera.serving.telemetry import read_route

    def _no_toolchain():
        raise RuntimeError("no nvcc on this box")

    monkeypatch.setattr(kernel_window_gemv, "_ext", _no_toolchain)
    got, want, layer, _m, _ = _drive(monkeypatch, MODE_STREAMED, m=2, seed=14)
    assert layer.tessera_native is not None
    assert not hasattr(layer, "tessera_gemv")
    rec = read_route(layer)
    assert rec is not None
    assert (rec["symbol"], rec["decoder"]) == layer.tessera_native.launch_pair
    assert (rec["symbol"], rec["decoder"]) in route.DENSE_LAUNCHES
    err = (got.float() - want.float()).abs().max().item()
    assert err / max(want.float().abs().max().item(), 1e-9) < 8e-3


@requires_cuda
def test_optional_gemv_extension_does_not_change_dense_compile_identity(monkeypatch):
    """Issue #91's invariant survives: record the op the current graph runs.

    With or without the optional reference GEMV extension, preparation now
    chooses the SAME native window graph. The compile identity must be stable
    and must name that op, not either retired GEMV/materialized branch.
    """
    import json

    from tessera import kernel_window_gemv
    from tessera.serving import compile_identity as ci

    def _no_toolchain():
        raise RuntimeError("no nvcc on this box")

    def _identity(mp):
        ci.reset_for_tests()
        cfg = types.SimpleNamespace(
            additional_config={},
            compilation_config=types.SimpleNamespace(
                mode=types.SimpleNamespace(name="VLLM_COMPILE")))
        # The mode is declared from ``get_quant_method``, before weights load;
        # the lane arrives at weight load, into the record that declared it.
        ci.declare_compile_identity_in(cfg, serve_mode=MODE_STREAMED)
        _g, _w, layer, _m, _ = _drive(mp, MODE_STREAMED)
        return layer, json.dumps(cfg.additional_config, sort_keys=True)

    with pytest.MonkeyPatch.context() as mp:
        gemv_layer, gemv = _identity(mp)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kernel_window_gemv, "_ext", _no_toolchain)
        fallback_layer, fallback = _identity(mp)
    with pytest.MonkeyPatch.context() as mp:
        _again_layer, again = _identity(mp)
    ci.reset_for_tests()

    assert gemv_layer.tessera_native is not None
    assert fallback_layer.tessera_native is not None
    # The identity names the op the module's graph runs: one of the two dense
    # launches the route publishes (contract v43 added the fused window
    # kernel's dense identity beside the Triton GEMM), decided at weight load.
    assert gemv_layer.tessera_symbol in {symbol for symbol, _ in route.DENSE_LAUNCHES}
    assert gemv_layer.tessera_symbol in gemv
    assert fp8_gemv.STREAMED_APPLY_OP not in gemv
    assert gemv == fallback == again, "one packed graph must keep one compile identity"


def _synthetic_parsed(rows, cols, rates, seed=0):
    """A ParsedUnit stand-in carrying a raw window body (only what prepare reads)."""
    from types import SimpleNamespace

    from tessera.alphabet import E4M3_GRID
    from tessera.manifest import BodyKind, RotationState, ScalePlaneKind

    g = torch.Generator(device="cpu").manual_seed(seed)
    rate = torch.tensor(list(rates), dtype=torch.int64)
    body = (torch.randint(0, 1 << 16, (rows, cols), generator=g) & ((1 << rate) - 1)).to(torch.uint8)
    codes = torch.randint(0, 256, (1 << 14,), generator=g).to(torch.uint8)
    scale_rows = (torch.rand(rows, generator=g, dtype=torch.float16) + 0.5)
    unit = SimpleNamespace(
        body=BodyKind.WINDOW, scale_plane=ScalePlaneKind.CHANNEL,
        release_index=torch.zeros(0, dtype=torch.int64), diagonals=None,
        rotation=RotationState.NONE, window_codes=codes.cpu(), window_bits=14,
        scale_rows=scale_rows, scale_global=0.75, body_bits=body, rates=tuple(rates),
        initial_state=None, span=1)
    return SimpleNamespace(name="weight", unit=unit, grid=E4M3_GRID,
                           forests=None, code=None, body=BodyKind.WINDOW)


@requires_cuda
def test_rate1_columns_fall_back_inside_the_decode_regime():
    """M >= 4 over a rate-1 column has no 8-row lane: the dispatch serves it
    materialised instead of raising, at M <= 8."""
    cols = 64
    rates = tuple(1 if c % 4 == 0 else 4 for c in range(cols))
    parsed = _synthetic_parsed(512, cols, rates)
    expected = fp8_gemv.reference_bytes_for_test(parsed)
    holder = fp8_gemv.prepare_fp8_gemv([("weight", parsed)], device="cuda", expected=expected)
    assert holder.rate_one
    x2 = torch.randn(2, cols, device="cuda").bfloat16()
    a_q, a_scale = _reference_fp8_quant(x2.contiguous())
    scale_b = expected[1].view(1, -1)
    y2 = fp8_gemv.streamed_apply(a_q, a_scale, scale_b, *holder.op_args())
    assert y2.shape == (2, 512)
    x4 = torch.randn(4, cols, device="cuda").bfloat16()
    b_q, b_scale = _reference_fp8_quant(x4.contiguous())
    y4 = fp8_gemv.streamed_apply(b_q, b_scale, scale_b, *holder.op_args())
    assert y4.shape == (4, 512)
    w = expected[0].view(torch.float8_e4m3fn).float()
    # The reference runs the SAME quantised activations the dispatch consumed
    # (``_reference_fp8_quant`` records the values it represents): raw-x would
    # charge the test the quantiser's own error.  Each path is referenced in
    # the rounding IT consumes, and since #110 those are DIFFERENT roundings.
    # The M = 2 GEMV path hands the kernel the E4M3 CODES rounded to bf16 --
    # exact, an E4M3 code has 4 significand bits -- and multiplies ``a_scale``
    # into the fp32 output; referencing it against ``bf16(a_q * a_scale)``
    # instead would pin the folded arithmetic the fix removed, which is what
    # this assertion did until the first GPU run of the fixed lane caught it.
    # The M = 4 case falls to ``_scaled_mm``, which multiplies the fp8 values
    # directly and applies both scales in its own fp32 epilogue.  The
    # ``a_scale`` on the GEMV row scales the accumulation bound with the
    # result, so the tolerance travels with it.
    cases = ((y2, a_q.float().to(torch.bfloat16), a_scale.double()),
             (y4, b_q.float() * b_scale, 1.0))
    for y, a_val, post in cases:
        ref = ((w.double() * expected[1].double()[:, None]) @ a_val.double().t()).t() * post
        bound = _fp32_bound(w, expected[1], a_val) * post
        assert bool(((y.double() - ref).abs() <= _bf16_tol(bound, ref)).all())


@requires_cuda
def test_the_dispatch_survives_a_compiled_forward_with_a_dynamic_token_dim(monkeypatch):
    """One packed native graph serves M = 1..8 and M = 64 without recompile."""
    from tessera.serving.telemetry import read_route
    torch._dynamo.reset()
    # _drive is a plain helper (no decorator); call it directly.
    _got, _want, layer, method, _ = _drive(monkeypatch, MODE_STREAMED, m=2, seed=15)
    compiled = torch.compile(lambda x: method.apply(layer, x))

    def x_for(M, seed):
        x = torch.randn(M, layer.tessera_columns, device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(seed)).bfloat16()
        torch._dynamo.decorators.mark_unbacked(x, 0)
        return x

    for i, M in enumerate((2, 1, 4, 8, 64)):
        with torch._dynamo.config.patch(error_on_recompile=(i > 0)):
            y = compiled(x_for(M, 500 + M))
        assert tuple(y.shape) == (M, layer.tessera_rows) and y.dtype == torch.bfloat16
    rec = read_route(layer)
    assert rec is not None
    assert str(rec["shape"]).startswith("M*:")
    assert (rec["symbol"], rec["decoder"]) == layer.tessera_native.launch_pair
    assert (rec["symbol"], rec["decoder"]) in route.DENSE_LAUNCHES


# --- the contract publishes what the serve loads --------------------------------

def test_the_gemv_prefix_is_the_constant_the_load_path_asks_for():
    """The published prefix IS the module name the JIT load asks for."""
    from tessera.serving import ext
    assert fp8_gemv.GEMV_MODULE_NAME == "tessera_window_gemv"
    entry = next(e for e in ext.NATIVE_EXTENSIONS
                 if e["module_name_prefix"] == fp8_gemv.GEMV_MODULE_NAME)
    assert entry["filename_glob"] == "tessera_window_gemv*.so"
    captured = _capture_window_gemv_load()
    assert captured["name"] == ext.WINDOW_GEMV_MODULE_NAME


class _Captured(Exception):
    pass


def _capture_window_gemv_load():
    """Run ``kernel_window_gemv._ext`` up to the JIT call and return what it
    would hand ``torch.utils.cpp_extension.load`` -- no toolchain, no GPU: the
    device capability is stubbed and ``load`` raises before building."""
    import os

    import torch.utils.cpp_extension as cpp

    from tessera import kernel_window_gemv as kg

    seen = {}

    def fake_load(**kwargs):
        seen.update(kwargs)
        raise _Captured()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cpp, "load", fake_load)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 1))
        mp.setenv("TORCH_EXTENSIONS_DIR", os.path.join(os.path.expanduser("~"), "tmp",
                                                       "torch-ext-gemv-test"))
        kg._ext.cache_clear()
        try:
            with pytest.raises(_Captured):
                kg._ext()
        finally:
            kg._ext.cache_clear()
    return seen


def test_the_published_source_is_the_file_the_loader_compiles():
    """The contract's ``native_extensions[].source`` for the window GEMV names
    the file ``kernel_window_gemv._ext`` hands the JIT -- the same inode, not a
    second copy that happened to be byte-identical today (#134: the loader
    built ``tessera/csrc/window_gemv.cu`` while the contract published
    ``tessera/serving/csrc/window_gemv.cu``)."""
    import os

    from tessera.serving import ext
    captured = _capture_window_gemv_load()
    assert len(captured["sources"]) == 1, captured["sources"]
    built = captured["sources"][0]
    published = ext.native_source_path(fp8_gemv.GEMV_MODULE_NAME)
    assert os.path.samefile(built, published), (built, published)


def test_the_census_expectations_come_from_the_route():
    """What each REGIME may report, and since tessera#538 it is ONE launch.

    ``decode`` is the one-row forward and ``batch`` is every M > 1
    (``contract.CENSUS_PHASE_REGIMES``), which is the vocabulary a census
    record is stamped in.  This function derives its answer from
    ``scheme.ROUTE_LAUNCHES``, and that table used to carry the window-GEMV
    lane's three dense rows: the lane's own ``gemv`` in both regimes, the torch
    window decode in both, and the kernel-decoded tile under the stock GEMM in
    ``batch`` alone.

    ``1b767a207`` left ``fp8_route.apply`` making one launch -- the packed native window
    GEMM, at every M and in both residencies -- and contract v31 dropped the
    retired rows from the table, so the expectation a census compares a served
    record against became that one pair.  Contract v43 added the fused window
    kernel's dense identity as a second launch the route decides per module
    at weight load, so the expectation is now exactly the route's own
    ``DENSE_LAUNCHES`` -- two pairs, of which any one module stamps one.
    Contract v46 adds the E4M3 instruction library's dense identity as a
    third, experimental pair: a census reads the experimental view, so the
    expectation is three.  Contract v56 adds the decode-once prefill lane as a
    fourth experimental pair, eager-only: a compiled census does not expect it.
    The unscoped census includes both Triton operand types and both two-term launches.
    Asserted as EQUALITY, because the defect this whole file is about was an
    expectation wider than the dispatch.

    A note on where this function lives, which the equality makes visible: it
    still belongs to ``fp8_gemv``, and ``fp8_route.apply`` does not import it.  The census tool
    reads it all the same, so it is right about the serve and housed in the
    wrong module; moving it is follow-up, not part of the withdrawal.
    """
    expected = set(route.DENSE_LAUNCHES)
    assert (WINDOW_GEMM_SYMBOL, telemetry.DECODER_NATIVE_WINDOW_GEMM) in expected
    assert {route.DENSE_FUSED_T2_LAUNCH, route.DENSE_FUSED_MMA_E4M3_T2_LAUNCH} <= expected
    assert scheme.DENSE_WINDOW_FP8_F16 in expected
    go = fp8_gemv.census_expected(compiled=False)
    assert go["decode"] == expected - {route.DENSE_DECODE_ONCE_LAUNCH}
    assert go["batch"] == expected
    for m in (255, 256):
        pairs = fp8_gemv.census_expected(compiled=False, m=m, activation_contract=route.ACTIVATION_CONTRACT)
        assert (route.DENSE_DECODE_ONCE_LAUNCH in pairs["batch"]) == (m >= 256)
        assert route.DENSE_FUSED_T2_LAUNCH not in pairs["batch"]
    gc = fp8_gemv.census_expected(compiled=True)
    assert gc["decode"] == expected - scheme.EAGER_ONLY_LAUNCHES
    assert gc["batch"] == expected - scheme.EAGER_ONLY_LAUNCHES
    assert route.DENSE_DECODE_ONCE_LAUNCH in scheme.EAGER_ONLY_LAUNCHES
