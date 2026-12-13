import json
import os
import re

import pytest
import torch

from tessera.e4m3_operands import E2M1_MMA_PLATFORMS
from tessera.multi_term_nvfp4 import dequantize_nvfp4_multi_term, quantize_nvfp4_multi_term
from tessera.serving import nvfp4_quant


@pytest.mark.parametrize("token", (*E2M1_MMA_PLATFORMS, "sm_80", "sm_86", "sm_89", "gfx1201", None, ""))
def test_extension_platform_gate(monkeypatch, token):
    monkeypatch.setattr(nvfp4_quant, "probed_platform_token", lambda device, torch: token)
    loaded = []
    monkeypatch.setattr(nvfp4_quant, "_load", lambda token, *configuration: loaded.append(token))
    if token in E2M1_MMA_PLATFORMS:
        nvfp4_quant.extension()
        assert loaded == [token]
    else:
        with pytest.raises(ValueError, match="cannot run multi-term NVFP4"):
            nvfp4_quant.extension()
        assert loaded == []


def test_codes_scales_and_residuals():
    # With a row maximum of 2688 the input scale is exactly one.
    row = torch.zeros(64)
    row[:16] = torch.tensor([6, -6, .25, .75, 1.25, 1.75, 2.5, 3.5,
                             5, -5, -.25, -.75, -1.25, -1.75, -2.5, -3.5])
    row[16] = 2688
    row[32] = 6 * 2**-10  # UE4M3 underflow tie.
    x = torch.stack((row, torch.zeros_like(row), torch.randn(64, generator=torch.Generator().manual_seed(19))))
    q, sf, a = quantize_nvfp4_multi_term(x, 4)
    assert q.shape == (4, 3, 32)
    assert q[0, 0, :8].tolist() == [0xf7, 0x20, 0x42, 0x64, 0xe6, 0xa8, 0xca, 0xec]
    assert sf[0, 0].tolist() == [0x38, 0x7e, 0, 0]
    assert a[0, 0] == 1
    assert torch.all(q[:, 1] == 0) and torch.all(sf[:, 1] == 0)
    assert torch.all(a[:, 1] == 1)
    before = x.double().norm()
    for t in range(1, 5):
        prefix = quantize_nvfp4_multi_term(x, t)
        assert all(torch.equal(short, long[:t]) for short, long in zip(prefix, (q, sf, a)))
        after = (dequantize_nvfp4_multi_term(*prefix, dtype=torch.float64) - x).norm()
        assert after < before
        before = after


def test_tiny_rows():
    x = torch.tensor([2**-149, 2**-133, 2**-100], dtype=torch.float32)[:, None].repeat(1, 64)
    q, sf, a = quantize_nvfp4_multi_term(x, 4)
    assert torch.isfinite(a).all() and (a > 0).all()
    assert not q[:, 0].any() and not sf[:, 0].any()
    decoded = dequantize_nvfp4_multi_term(q, sf, a)
    assert torch.equal(decoded[0], torch.zeros_like(decoded[0]))
    assert torch.equal(decoded[2], x[2])


@pytest.mark.parametrize('x,terms,field', [
    (torch.empty(64), 1, '2-D'), (torch.empty(0, 64), 1, 'nonempty'),
    (torch.empty(2, 0), 1, 'nonempty'), (torch.empty(1, 65), 2, '64'),
    (torch.zeros(64, 2).T, 2, 'contiguous'), (torch.ones(1, 64).long(), 2, 'floating'),
    (torch.full((1, 64), float('inf')), 1, 'finite'), (torch.full((1, 64), float('nan')), 1, 'finite'),
    (torch.empty(1, 64), 5, 'num_terms'), (torch.empty(1, 64), True, 'num_terms'),
])
def test_refuses_input(x, terms, field):
    with pytest.raises(ValueError, match=field):
        quantize_nvfp4_multi_term(x, terms)


def test_reference_uses_fp32_with_fp64_default():
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(53)).bfloat16()
    before = quantize_nvfp4_multi_term(x, 4)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        after = quantize_nvfp4_multi_term(x, 4)
    finally:
        torch.set_default_dtype(old)
    assert all(torch.equal(p, v) for p, v in zip(before, after))


def test_direct_bf16_rounding_at_midpoints():
    from tessera.multi_term_nvfp4 import round_fp64_to_bf16

    mid = torch.tensor([1 + 1/256, 1 + 3/256, 2**-134], dtype=torch.float64)
    above = torch.nextafter(mid, torch.full_like(mid, torch.inf))
    below = torch.nextafter(mid, torch.zeros_like(mid))
    values = torch.stack((below, mid, above))
    expected = torch.tensor([[1, 1+1/128, 0], [1, 1+2/128, 0], [1+1/128, 1+2/128, 2**-133]],
                            dtype=torch.bfloat16)
    for sign in (-1, 1):
        assert torch.equal(round_fp64_to_bf16(sign*values), sign*expected)


def test_quantize_cuda_signature_minimal():
    import inspect
    from tessera.multi_term_nvfp4 import quantize_nvfp4_multi_term_cuda

    assert tuple(inspect.signature(quantize_nvfp4_multi_term_cuda).parameters) == ("x", "num_terms")


def test_routed_moe_reference_and_padding_mask():
    import math
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe_reference

    # Independent hand-derived closed-form oracle using exact raw NVFP4 dyadic weights (sf=0x38 -> 1.0, wg=1.0).
    # Row 0: x[0, 0] = 2.0 (exact 1-term NVFP4), routed to experts [0, 2] with weights [0.75, 0.25].
    # Row 1: x[1, 0] = 2688.0, x[1, 16] = 1.0; term 1 encodes col 16 as 6 * (11/64) = 1.03125,
    #        and term 2 cancels the -1/32 residual exactly to 1.0. Routed to duplicate experts [1, 1].
    # Row 2: padded (NaN activations & weights) -> exact zeros.
    m, k, n, experts, top_k = 3, 64, 64, 3, 2
    x = torch.zeros((m, k), dtype=torch.bfloat16)
    x[0, 0] = 2.0
    x[1, 0] = 2688.0
    x[1, 16] = 1.0
    x[2, :] = float("nan")

    topk_ids = torch.tensor([[0, 2], [1, 1], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.75, 0.25], [0.625, 0.375], [float("nan"), float("nan")]], dtype=torch.float32)
    is_padding = torch.tensor([False, False, True], dtype=torch.bool)

    w13_q = torch.zeros((experts, 2 * n, k // 2), dtype=torch.uint8)
    w13_s = torch.full((experts, 2 * n, k // 16), 0x38, dtype=torch.uint8)
    w13_g = torch.ones((experts,), dtype=torch.float32)
    # E2M1 codes: 0x01=0.5, 0x02=1.0, 0x03=1.5, 0x04=2.0, 0x05=3.0, 0x0a=-1.0, 0x0c=-2.0.
    w13_q[0, 0, 0] = 0x02    # expert 0 gate[0] <- 1.0 * x[0]
    w13_q[0, n, 0] = 0x04    # expert 0 up[0]   <- 2.0 * x[0]
    w13_q[1, 0, 8] = 0x02    # expert 1 gate[0] <- 1.0 * x[16]
    w13_q[1, n, 8] = 0x05    # expert 1 up[0]   <- 3.0 * x[16]
    w13_q[2, 0, 0] = 0x0a    # expert 2 gate[0] <- -1.0 * x[0]
    w13_q[2, n, 0] = 0x03    # expert 2 up[0]   <- 1.5 * x[0]
    w13 = (w13_q, w13_s, w13_g)

    w2_q = torch.zeros((experts, k, n // 2), dtype=torch.uint8)
    w2_s = torch.full((experts, k, n // 16), 0x38, dtype=torch.uint8)
    w2_g = torch.ones((experts,), dtype=torch.float32)
    w2_q[0, 0, 0] = 0x02     # expert 0 out[0] <- 1.0 * inter[0]
    w2_q[0, 1, 0] = 0x0c     # expert 0 out[1] <- -2.0 * inter[0]
    w2_q[1, 0, 0] = 0x04     # expert 1 out[0] <- 2.0 * inter[0]
    w2_q[2, 0, 0] = 0x02     # expert 2 out[0] <- 1.0 * inter[0]
    w2_q[2, 2, 0] = 0x01     # expert 2 out[2] <- 0.5 * inter[0]
    w2 = (w2_q, w2_s, w2_g)

    def bf16(val):
        return torch.tensor(val, dtype=torch.float32).bfloat16().float().item()

    def swiglu_bf16(g, u):
        return bf16((g / (1.0 + math.exp(-g))) * u)

    c0 = swiglu_bf16(2.0, 4.0)
    c2 = swiglu_bf16(-2.0, 3.0)
    c1_t2 = swiglu_bf16(1.0, 3.0)
    c1_t1 = swiglu_bf16(1.03125, 3.09375)

    expected_t2 = torch.zeros((m, k), dtype=torch.bfloat16)
    expected_t2[0, 0] = bf16(0.75 * c0 + 0.25 * c2)
    expected_t2[0, 1] = bf16(0.75 * (-2.0 * c0))
    expected_t2[0, 2] = bf16(0.25 * (0.5 * c2))
    expected_t2[1, 0] = bf16(0.625 * (2.0 * c1_t2) + 0.375 * (2.0 * c1_t2))

    counter = torch.zeros(4, dtype=torch.int64)
    actual_t2 = nvfp4_multi_term_routed_moe_reference(
        x, topk_ids, topk_weights, w13, w2, 2, is_padding=is_padding, call_counter=counter,
    )
    assert actual_t2.shape == (m, k) and actual_t2.dtype == torch.bfloat16
    assert torch.equal(actual_t2, expected_t2)
    assert counter.tolist() == [1, 2, 4, 0]

    # At terms=1, Row 1 keeps the 1-term quantization value 1.03125 (distinct from terms=2).
    actual_t1 = nvfp4_multi_term_routed_moe_reference(
        x, topk_ids, topk_weights, w13, w2, 1, is_padding=is_padding,
    )
    expected_row1_t1 = torch.zeros(k, dtype=torch.bfloat16)
    expected_row1_t1[0] = bf16(0.625 * (2.0 * c1_t1) + 0.375 * (2.0 * c1_t1))
    assert torch.equal(actual_t1[1], expected_row1_t1)
    assert not torch.equal(actual_t1[1], actual_t2[1])

    all_pad = torch.ones(m, dtype=torch.bool)
    zeros = nvfp4_multi_term_routed_moe_reference(
        x, topk_ids, topk_weights, w13, w2, 2, is_padding=all_pad, call_counter=counter,
    )
    assert torch.equal(zeros, torch.zeros_like(zeros))
    assert counter.tolist() == [1, 2, 4, 1]

    x_fin = x.clone()
    x_fin[2] = 0.0
    w_fin = topk_weights.clone()
    w_fin[2] = 0.5
    with pytest.raises(ValueError, match="finite"):
        nvfp4_multi_term_routed_moe_reference(x, topk_ids, w_fin, w13, w2, 2)
    with pytest.raises(ValueError, match="activation"):
        nvfp4_multi_term_routed_moe_reference(x_fin, topk_ids, w_fin, w13, w2, 2, activation="gelu")
    with pytest.raises(ValueError, match="is_padding"):
        nvfp4_multi_term_routed_moe_reference(x_fin, topk_ids, w_fin, w13, w2, 2,
                                              is_padding=torch.zeros(m, dtype=torch.int32))
    with pytest.raises(ValueError, match="call_counter"):
        nvfp4_multi_term_routed_moe_reference(x_fin, topk_ids, w_fin, w13, w2, 2,
                                              call_counter=torch.zeros(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="out of range"):
        nvfp4_multi_term_routed_moe_reference(
            x_fin, torch.tensor([[0, 3], [0, 0], [0, 0]], dtype=torch.int32), w_fin, w13, w2, 2,
        )
    # B5: m > 65535 must be refused by name before launch (even when all-padded).
    x_big = torch.zeros((65536, k), dtype=torch.bfloat16)
    ids_big = torch.zeros((65536, 1), dtype=torch.int32)
    w_big = torch.ones((65536, 1), dtype=torch.float32)
    pad_big = torch.ones(65536, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"m must be <= 65535"):
        nvfp4_multi_term_routed_moe_reference(x_big, ids_big, w_big, w13, w2, 1, is_padding=pad_big)


class _Jit(Exception):
    """Carries the name and the flags of one JIT call."""


@pytest.fixture
def retained(tmp_path, monkeypatch):
    """Make one retained row per platform from the flags of the JIT call, then forbid each build."""
    import hashlib
    from importlib import util
    from importlib.machinery import SourceFileLoader
    from types import SimpleNamespace

    from torch.utils import cpp_extension
    from tessera import native_identity

    def jit(name, sources, *, extra_cuda_cflags, **kwargs):
        raise _Jit(name, extra_cuda_cflags)

    built, records, rows = tmp_path / "built", tmp_path / "records", {}
    records.mkdir()
    with monkeypatch.context() as patch:
        patch.delenv("TESSERA_LOAD_BUILT", raising=False)
        patch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "jit"))
        patch.setattr(cpp_extension, "load", jit)
        for token in E2M1_MMA_PLATFORMS:
            with pytest.raises(_Jit) as call:
                nvfp4_quant._load.__wrapped__(token)
            name, flags = call.value.args
            library = built / name / f"{name}.so"
            library.parent.mkdir(parents=True)
            library.write_bytes(f"token = {token!r}".encode())
            digest = hashlib.sha256(library.read_bytes()).hexdigest()
            rows[token] = dict(key=f"{name}:{token}", name=name, cflags=flags, library_so_sha256=digest,
                               library_canonical_code_sha256=digest, cubin_canonical_sha256s=[digest])
    spec = util.spec_from_file_location
    monkeypatch.setattr(util, "spec_from_file_location",
                        lambda name, path: spec(name, path, loader=SourceFileLoader(name, str(path))))
    monkeypatch.setattr(native_identity, "loaded_native_identity", lambda lib, *a, **kw: {"path": lib.__file__})
    monkeypatch.setattr(cpp_extension, "load", lambda *a, **kw: pytest.fail("NVFP4 started a retained build"))
    monkeypatch.setattr(cpp_extension, "_get_build_directory",
                        lambda *a, **kw: pytest.fail("NVFP4 created a retained build directory"))
    monkeypatch.setenv("TESSERA_LOAD_BUILT", str(built))
    monkeypatch.setenv("NATIVE_LIBRARY_RECORD_DIR", str(records))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "forbidden"))

    def write(*libraries):
        (built / "build.json").write_text(json.dumps({"libraries": libraries}))

    def recorded():
        return [json.loads(line) for line in (records / f"pid-{os.getpid()}.jsonl").read_text().splitlines()]

    yield SimpleNamespace(built=built, rows=rows, write=write, recorded=recorded)
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("token,name", [("sm_121", "tessera_multi_term_nvfp4"),
                                        ("sm_120", "tessera_multi_term_nvfp4_sm120")])
def test_retained_library_loads_without_a_build(retained, monkeypatch, token, name):
    monkeypatch.setattr(nvfp4_quant, "probed_platform_token", lambda device, torch: token)
    monkeypatch.setattr(nvfp4_quant, "_load", nvfp4_quant._load.__wrapped__)
    retained.write(*retained.rows.values())
    assert nvfp4_quant.extension().token == token
    row = retained.rows[token]
    record, = retained.recorded()
    assert row["name"] == name
    assert (record["name"], record["key"], record["sha256"], record["identity_check"]) == (
        name, row["key"], row["library_so_sha256"], "PASS")


def _swap(flags, old, *new):
    at = flags.index(old)
    return [*flags[:at], *new, *flags[at + 1:]]


def _gencode(token, **kwargs):
    return nvfp4_quant.offload_flags(token, joined=True, **kwargs)[0]


_ROUTES = [f"-DROUTES_T{t}={routes}" for t, routes in enumerate(nvfp4_quant.ROUTE_CAPACITIES, 1)]
_OTHER = dict(zip(E2M1_MMA_PLATFORMS, reversed(E2M1_MMA_PLATFORMS)))
_BAD_FLAGS = {
    "no --fmad=false": lambda flags, token: _swap(flags, "--fmad=false"),
    "--fmad=true after --fmad=false": lambda flags, token: [*flags, "--fmad=true"],
    **{f"no {flag}": lambda flags, token, flag=flag: _swap(flags, flag) for flag in _ROUTES},
    **{f"{flag}0": lambda flags, token, flag=flag: _swap(flags, flag, f"{flag}0") for flag in _ROUTES},
    "second ROUTES_T1": lambda flags, token: [*flags, f"{_ROUTES[0]}0"],
    "generic arch": lambda flags, token: _swap(flags, _gencode(token, arch_specific=True), _gencode(token)),
    "arch of the other platform": lambda flags, token: _swap(
        flags, _gencode(token, arch_specific=True), _gencode(_OTHER[token], arch_specific=True)),
    "second arch": lambda flags, token: [*flags, _gencode(_OTHER[token], arch_specific=True)],
}


@pytest.mark.parametrize("fault", _BAD_FLAGS)
def test_retained_library_needs_the_flags_of_the_jit_build(retained, fault):
    for accepted, (token, row) in enumerate(retained.rows.items(), 1):
        retained.write(row)
        assert nvfp4_quant._load.__wrapped__(token).token == token
        bad = _BAD_FLAGS[fault](row["cflags"], token)
        retained.write(dict(row, cflags=bad))
        with pytest.raises(RuntimeError, match=re.escape(
                f"for {token}: build.json cflags {bad} are not the JIT flags {row['cflags']}")):
            nvfp4_quant._load.__wrapped__(token)
        assert len(retained.recorded()) == accepted


@pytest.mark.parametrize("fault,error,message", [
    ("no record directory", RuntimeError, "NATIVE_LIBRARY_RECORD_DIR must name an existing directory"),
    ("record directory in the built tree", RuntimeError, "NATIVE_LIBRARY_RECORD_DIR must name an existing directory"),
    ("no build.json", FileNotFoundError, "build.json"),
    ("empty TESSERA_LOAD_BUILT", FileNotFoundError, "build.json"),
    ("no library row", RuntimeError, "build.json must name exactly one retained library"),
    ("two library rows", RuntimeError, "build.json must name exactly one retained library"),
])
@pytest.mark.parametrize("token", E2M1_MMA_PLATFORMS)
def test_retained_mode_refuses_without_a_build(retained, monkeypatch, tmp_path, token, fault, error, message):
    retained.write(retained.rows[token])
    assert nvfp4_quant._load.__wrapped__(token).token == token
    if fault == "no record directory":
        monkeypatch.delenv("NATIVE_LIBRARY_RECORD_DIR")
    elif fault == "record directory in the built tree":
        monkeypatch.setenv("NATIVE_LIBRARY_RECORD_DIR", str(retained.built))
    elif fault == "no build.json":
        (retained.built / "build.json").unlink()
    elif fault == "empty TESSERA_LOAD_BUILT":
        (tmp_path / "empty").mkdir()
        monkeypatch.chdir(tmp_path / "empty")
        monkeypatch.setenv("TESSERA_LOAD_BUILT", "")
    elif fault == "no library row":
        retained.write(retained.rows[_OTHER[token]])
    else:
        retained.write(retained.rows[token], retained.rows[token])
    with pytest.raises(error, match=message):
        nvfp4_quant._load.__wrapped__(token)
    assert len(retained.recorded()) == 1


@pytest.fixture
def cached(monkeypatch):
    """Clear the process cache of the NVFP4 library before and after one test."""
    nvfp4_quant._load.cache_clear()
    yield
    nvfp4_quant._load.cache_clear()


@pytest.mark.parametrize("token", E2M1_MMA_PLATFORMS)
def test_cached_extension_follows_the_retained_configuration(retained, cached, monkeypatch, tmp_path, token):
    monkeypatch.setattr(nvfp4_quant, "probed_platform_token", lambda device, torch: token)
    retained.write(retained.rows[token])
    first = nvfp4_quant.extension()
    assert nvfp4_quant.extension() is first and len(retained.recorded()) == 1
    second = tmp_path / "records_b"
    second.mkdir()
    monkeypatch.setenv("NATIVE_LIBRARY_RECORD_DIR", str(second))
    assert nvfp4_quant.extension().token == token
    assert len((second / f"pid-{os.getpid()}.jsonl").read_text().splitlines()) == 1
    bank = tmp_path / "bank_b"
    bank.mkdir()
    (bank / "build.json").write_text(json.dumps({"libraries": [retained.rows[_OTHER[token]]]}))
    monkeypatch.setenv("TESSERA_LOAD_BUILT", str(bank))
    with pytest.raises(RuntimeError, match="build.json must name exactly one retained library"):
        nvfp4_quant.extension()
    monkeypatch.setenv("TESSERA_LOAD_BUILT", str(retained.built))
    monkeypatch.delenv("NATIVE_LIBRARY_RECORD_DIR")
    with pytest.raises(RuntimeError, match="NATIVE_LIBRARY_RECORD_DIR must name an existing directory"):
        nvfp4_quant.extension()


@pytest.mark.parametrize("token", E2M1_MMA_PLATFORMS)
def test_cached_jit_extension_does_not_answer_for_a_retained_bank(retained, cached, monkeypatch, tmp_path, token):
    from types import SimpleNamespace

    from torch.utils import cpp_extension

    monkeypatch.setattr(nvfp4_quant, "probed_platform_token", lambda device, torch: token)
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda name, verbose: str(tmp_path / "jit" / name))
    monkeypatch.setattr(cpp_extension, "load", lambda *a, **kw: SimpleNamespace(token="jit"))
    monkeypatch.delenv("TESSERA_LOAD_BUILT")
    assert nvfp4_quant.extension().token == "jit"
    retained.write(retained.rows[_OTHER[token]])
    monkeypatch.setenv("TESSERA_LOAD_BUILT", str(retained.built))
    with pytest.raises(RuntimeError, match="build.json must name exactly one retained library"):
        nvfp4_quant.extension()


def _load_nvfp4(patch, root, token):
    from tessera.serving.nvfp4_quant import _load

    return _load.__wrapped__(token).__file__


@pytest.mark.parametrize("token", ["sm_120", "sm_121"])
def test_second_link_preserves_nvfp4_mapping(tmp_path, token):
    from _jit_output_check import check_mapped_output

    check_mapped_output(_load_nvfp4, tmp_path, token)


def test_half_decode_divides_before_rounding_the_multiplier():
    x = torch.full((1, 64), 1 / 32)
    terms = quantize_nvfp4_multi_term(x, 1)
    decoded = dequantize_nvfp4_multi_term(*terms, dtype=torch.float16)
    assert decoded.dtype == torch.float16 and torch.equal(decoded, x.half())


def test_launch_quantize_register_widths_hold_their_static_asserts():
    """#3088 OPT-5: K = 7168 has a register-resident row encoder, and every
    specialised (K, Lanes) in ``launch_quantize`` meets the kernel static_asserts."""
    from pathlib import Path

    src = (Path(nvfp4_quant.__file__).resolve().parent / "csrc" / "multi_term_nvfp4.cu").read_text()
    body = src[src.index("void launch_quantize("):]
    body = body[:body.index("C10_CUDA_KERNEL_LAUNCH_CHECK();")]
    branches = re.findall(r"if \(k == (\d+)\) \{(.*?)\}", body, re.S)
    widths = {}
    for k, branch in branches:
        k = int(k)
        small, vec8, fallback = (
            re.search(r"if \(rows <= 32\) run_pairs\.template operator\(\)<(\d+), (\d+)>\(\);", branch),
            re.search(r"else if \(vec8_ok\) run_vec8\.template operator\(\)<(\d+)>\(\);", branch),
            re.search(r"else run_pairs\.template operator\(\)<(\d+), (\d+)>\(\);", branch),
        )
        assert small and vec8 and fallback, f"K={k}: dispatch is not rows<=32 pairs / vec8 / pairs"
        assert {int(small[1]), int(vec8[1]), int(fallback[1])} == {k}, f"K={k}: a template K differs"
        for lanes in (int(small[2]), int(fallback[2])):
            # quantize_pairs: K % (2 * Lanes) == 0, Lanes % 32 == 0 && Lanes <= 1024
            assert k % (2 * lanes) == 0 and lanes % 32 == 0 and lanes <= 1024, (k, lanes)
        # quantize_vec8: K % 256 == 0, Lanes = K / 8, Lanes % 32 == 0 && Lanes <= 1024
        assert k % 256 == 0 and (k // 8) % 32 == 0 and k // 8 <= 1024, k
        widths[k] = k // (2 * int(fallback[2]))
    assert 7168 in widths, f"launch_quantize has no K = 7168 encoder: {sorted(widths)}"
    others = [pairs for k, pairs in widths.items() if k != 7168]
    assert widths[7168] <= max(others), "the K = 7168 fallback holds more registers than any other width"
