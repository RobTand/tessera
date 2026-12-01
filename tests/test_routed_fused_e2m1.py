"""The fused window kernel's E2M1 family (``tessera.routed_fused_e2m1``).

The library runs the Tessera-4 wire (the E2M1x2 window body over the LUT16
scale plane) on the block-scaled FP4 instruction.  The oracle is the reader's
own decode: each expert's weight is ``e2m1(code) * ue4m3(lut[nibble])``
from ``decode._decode_window`` and the unit's LUT, and each activation is the
dequantised ``scaled_fp4_quant`` output the kernel consumes.  Held here:

* one-hot activations make every output one exact product, so the kernel must
  equal the reference's own rounding sequence bit for bit -- that pins every
  row, column, scale group and chunk position of every launch;
* dense activations stay within one bf16 rounding plus the fp32 accumulation
  bound ``K * 2^-23 * sum |a w| * ratio``, stage by stage on the exact input
  each stage consumes (gate/up, the SwiGLU epilogue, down, the served chain);
* a TP2 rank-1 row cut (a carried start state) computes the whole unit's rows
  bit for bit; two runs are bitwise equal; a CUDA-graph replay equals eager;
* the dense identity at M = 1..300 with and without a K split, and its split
  cap refused by name; rows that end inside a 256-row block (32, 128, 384:
  GLM-5.3's DSA indexer ``weights_proj`` and ``wk``, and a block and a half)
  write only their own rows, and a rank's row cut of a dense unit computes
  the whole unit's rows;
* the refusals by name and the chunk descriptors against a brute-force count.
  Serving-owner tests validate the native WINDOW intake and retained tensors.

GPU cases need sm_121 (the instruction exists on the architecture-specific
target only) and the runtime's ``scaled_fp4_quant``; they run inside the
pinned serving image (``experiments/routed_fused_tests.sh``).
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera import routed_fused as rf                   # noqa: E402
from tessera import routed_fused_e2m1 as fe              # noqa: E402
from tessera.errors import GrammarError                  # noqa: E402


def _sm121() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)


gpu = pytest.mark.skipif(not _sm121(), reason="the block-scaled FP4 instruction is sm_121a")

E, H, I = 4, 512, 1280
COUNTS = [1, 37, 64, 130]          # a single route, partial and whole superblocks
TOP_K = 2
L = 14
#: q256 128 (rate 1), 448 (rates 3/4), 512 (rate 2), 960 (7/8), 1024 (rate
#: 8): both one-run extremes, an even rate, and two two-run tables, one at
#: the largest slot.
Q256 = [128, 448, 512, 960, 1024]
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)


# ----------------------------------------------------------------------------- CPU
def test_activation_prefetch_defaults_off(monkeypatch):
    monkeypatch.delenv(fe.PREFETCH_ENV, raising=False)
    assert fe.activation_prefetch() == 0


@pytest.mark.parametrize("value", ["0", "4"])
def test_activation_prefetch_selects_only_declared_arms(monkeypatch, value):
    monkeypatch.setenv(fe.PREFETCH_ENV, value)
    assert fe.activation_prefetch() == int(value)


@pytest.mark.parametrize("value", ["", "1", "2", "04", "-1", "true", "8"])
def test_activation_prefetch_refuses_invalid_arms(monkeypatch, value):
    monkeypatch.setenv(fe.PREFETCH_ENV, value)
    with pytest.raises(GrammarError, match=fe.PREFETCH_ENV):
        fe.activation_prefetch()


@pytest.mark.parametrize("field", ["got", "reference", "bound"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("exact", [False, True])
def test_numeric_bound_refuses_nonfinite_values(field, value, exact):
    from experiments.t4_code.fused_e2m1_check import compare

    values = dict(got=torch.zeros(1, dtype=torch.bfloat16),
                  reference=torch.zeros(1, dtype=torch.float64), bound=torch.zeros(1, dtype=torch.float64))
    values[field][0] = value
    result = compare(values["got"], values["reference"], values["bound"], exact)
    assert not result["ok"] and result["nonfinite"][field] == 1


@pytest.mark.parametrize("exact", [False, True])
def test_numeric_bound_accepts_finite_exact_product(exact):
    from experiments.t4_code.fused_e2m1_check import compare

    result = compare(torch.ones(1, dtype=torch.bfloat16), torch.ones(1, dtype=torch.float64),
                     torch.zeros(1, dtype=torch.float64), exact)
    assert result["ok"]


def test_native_identity_hashes_real_executable_mapping():
    import hashlib
    from tessera.native_identity import loaded_native_identity

    path = Path(torch._C.__file__).resolve()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = loaded_native_identity(torch._C, fe.__file__, expected_sha256=expected)
    assert identity["path"] == str(path) and identity["sha256"] == expected
    assert identity["executable_mappings"]


def test_native_identity_refuses_wrong_declared_bytes():
    from tessera.native_identity import loaded_native_identity

    with pytest.raises(RuntimeError, match="loaded native bytes changed"):
        loaded_native_identity(torch._C, fe.__file__, expected_sha256="0" * 64)


def test_native_identity_refuses_unmapped_python_module():
    import json
    from tessera.native_identity import loaded_native_identity

    with pytest.raises(RuntimeError, match="not mapped from the hashed file inode"):
        loaded_native_identity(json, fe.__file__)


@pytest.fixture
def extension_boundary(monkeypatch):
    """Instrument only the compiler boundary; exercise the real _ext consumer."""
    from types import SimpleNamespace
    from torch.utils import cpp_extension

    fields = dict(BM=rf.BM, BN=fe.BN, HALF_ROWS=fe.HALF_ROWS, BK=fe.BK,
                  RATE_MIN=rf.RATE_MIN, RATE_MAX=rf.RATE_MAX, SLOT_WORDS_MAX=rf.SLOT_WORDS_MAX,
                  WORD_STAGES=fe.WORD_STAGES, DESC_WORDS=fe.DESC_WORDS, WINDOW_BITS=rf.WINDOW_BITS,
                  SMEM_FIXED_GATE_UP=fe.SMEM_FIXED[0], SMEM_FIXED_DOWN=fe.SMEM_FIXED[2],
                  FAMILY_FP8=False, FAMILY_MMA8=False, FAMILY_FP4=True, A_PREFETCH=0)
    compiled = SimpleNamespace(**fields)
    builds, loads = [], []

    def compile_boundary(**kwargs):
        loads.append(kwargs)
        return compiled

    def build_boundary(module, source_module, compile_fn):
        builds.append((module, source_module))
        return compile_fn("routed_fused_window.cu", f"owner-build/{module}", "sm_121", False)

    monkeypatch.setattr(cpp_extension, "load", compile_boundary)
    monkeypatch.setattr(fe, "build_library", build_boundary)
    monkeypatch.delenv(fe.CROSS_M_ENV, raising=False)
    monkeypatch.setattr(fe, "_LIB", None)
    monkeypatch.setattr(fe, "_WIDE_LIB", None)
    monkeypatch.setattr(fe, "_LIB_PREFETCH", None)
    return compiled, builds, loads


@pytest.mark.parametrize("arm", [0, 4])
@pytest.mark.parametrize("cross_m", ["0", "1"])
@pytest.mark.parametrize("value_prefetch", ["0", "4"])
def test_extension_consumer_freezes_distinct_compiled_arm(monkeypatch, extension_boundary, arm, cross_m, value_prefetch):
    compiled, builds, loads = extension_boundary
    compiled.A_PREFETCH = arm
    bm = fe.BM_WIDE if cross_m == "1" else fe.BM
    compiled.BM = bm
    compiled.SMEM_FIXED_GATE_UP = fe._smem_fixed(0, bm)
    compiled.SMEM_FIXED_DOWN = fe._smem_fixed(2, bm)
    monkeypatch.setenv(fe.PREFETCH_ENV, str(arm))
    monkeypatch.setenv(fe.CROSS_M_ENV, cross_m)
    monkeypatch.setenv("TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH", value_prefetch)
    assert fe._ext() is compiled
    module = fe.MODULE_NAME + ("_apf4" if arm else "") + ("_cross_m" if cross_m == "1" else "")
    assert builds == [(module, fe.MODULE_NAME_VALUE)]
    assert loads[0]["name"] == module and loads[0]["build_directory"] == f"owner-build/{module}"
    flags = loads[0]["extra_cuda_cflags"]
    assert "-DTESSERA_ROUTED_FUSED_FP4=1" in flags
    assert [f for f in flags if "FP4_A_PREFETCH" in f] == (
        ["-DTESSERA_ROUTED_FUSED_FP4_A_PREFETCH=4"] if arm else [])
    assert [f for f in flags if "FP4_CROSS_M" in f] == (
        ["-DTESSERA_ROUTED_FUSED_FP4_CROSS_M=1"] if cross_m == "1" else [])
    assert fe._ext() is compiled and len(builds) == len(loads) == 1
    assert (fe._WIDE_LIB is compiled and fe._LIB is None) if cross_m == "1" else (
        fe._LIB is compiled and fe._WIDE_LIB is None)
    monkeypatch.setenv(fe.PREFETCH_ENV, str(4 if arm == 0 else 0))
    with pytest.raises(GrammarError, match="changed after"):
        fe._ext()
    assert len(builds) == len(loads) == 1


@pytest.mark.parametrize("cross_m", ["0", "1"])
@pytest.mark.parametrize("field,value", [("A_PREFETCH", 4), ("BM", 32), ("BK", 32), ("FAMILY_FP4", False)])
def test_extension_consumer_refuses_incompatible_binary(monkeypatch, extension_boundary, cross_m, field, value):
    compiled, builds, loads = extension_boundary
    bm = fe.BM_WIDE if cross_m == "1" else fe.BM
    compiled.BM = bm
    compiled.SMEM_FIXED_GATE_UP = fe._smem_fixed(0, bm)
    compiled.SMEM_FIXED_DOWN = fe._smem_fixed(2, bm)
    monkeypatch.setenv(fe.PREFETCH_ENV, "0")
    monkeypatch.setenv(fe.CROSS_M_ENV, cross_m)
    setattr(compiled, field, value)
    with pytest.raises(GrammarError, match=f"built with {field}"):
        fe._ext()
    assert fe._LIB is None and fe._WIDE_LIB is None and len(builds) == len(loads) == 1


def _brute_desc(perm: torch.Tensor, n_lo: int, cols: int) -> torch.Tensor:
    out = torch.zeros(cols // 64, 4, dtype=torch.int64)
    hi = set(perm.tolist()[n_lo:])
    lo_before = 0
    for kc in range(cols // 64):
        m0 = sum(1 << c for c in range(32) if 64 * kc + c in hi)
        m1 = sum(1 << c for c in range(32) if 64 * kc + 32 + c in hi)
        out[kc] = torch.tensor([m0, m1, lo_before, 0])
        lo_before += sum(1 for c in range(64) if 64 * kc + c not in hi)
    return torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32)


@pytest.mark.parametrize("n_lo", [0, 1, 100, 255, 256])
def test_chunk_desc_is_the_brute_force_count(n_lo):
    g = torch.Generator().manual_seed(n_lo)
    perms = torch.stack([torch.randperm(256, generator=g) for _ in range(3)])
    got = fe.chunk_desc(perms, n_lo, 256)
    assert got.shape == (3, 4, 4) and got.dtype == torch.int32
    for e in range(3):
        assert torch.equal(got[e], _brute_desc(perms[e], n_lo, 256)), e


def test_every_pair_the_library_decodes_fits_sm121():
    """Every one-run rate and adjacent two-run pair at both launch shapes."""
    for lo in range(rf.RATE_MIN, rf.RATE_MAX + 1):
        for hi in ((lo, lo + 1) if lo < rf.RATE_MAX else (lo,)):
            pair = torch.tensor([lo, 0, 32, 0, hi, 32, 32, 0] if hi != lo else [lo, 0, 64, 0, 0, 64, 0, 0],
                                dtype=torch.int32)
            sw = rf.slot_words_for_pair(pair)
            for mode in (0, 2):
                assert fe.smem_bytes(mode, sw) <= rf.SM121_MAX_DYNAMIC_SMEM, (lo, hi, mode)
    assert fe.smem_bytes(0, 16) == 93_648


def test_the_dense_split_keeps_two_chunks_per_item():
    for cols in (256, 512, 1280, 4096):
        s = fe.dense_split_max(cols)
        assert (cols // fe.BK) // s >= 2 and (cols // fe.BK) // (s + 1) < 2, cols


def test_only_the_e2m1_library_takes_the_architecture_specific_target():
    base = rf._cflags("sm_121", True, True)
    assert not any("FP4" in f for f in base) and not any("121a" in f for f in base)
    fp4 = rf._cflags("sm_121", False, False, True)
    assert "-DTESSERA_ROUTED_FUSED_FP4=1" in fp4 and any("sm_121a" in f for f in fp4)





@pytest.mark.parametrize("field", ["packed", "scales", "k_split"])
def test_prequantized_dense_input_refuses_wrong_layout_before_native_launch(field):
    from test_resident_tensor_protocol import _e2m1_role

    role, _tensors = _e2m1_role(1)
    packed = torch.zeros((1, role.cols // 2), dtype=torch.uint8)
    scales = torch.zeros((1, role.cols // 16), dtype=torch.uint8)
    split = 1
    if field == "packed":
        packed = packed.float()
    elif field == "scales":
        scales = scales[:, :-1]
    else:
        split = fe.dense_split_max(role.cols) + 1
    with pytest.raises(GrammarError, match=field):
        fe.dense_forward_quantized(role, packed, scales, k_split=split)


def test_prequantized_empty_dense_input_keeps_supported_output_column_view():
    from test_resident_tensor_protocol import _e2m1_role

    role, _tensors = _e2m1_role(1)
    packed = torch.empty((0, role.cols // 2), dtype=torch.uint8)
    scales = torch.empty((0, role.cols // 16), dtype=torch.uint8)
    backing = torch.empty((0, role.rows + 32), dtype=torch.bfloat16)
    out = backing[:, :role.rows]
    assert fe.dense_forward_quantized(role, packed, scales, out=out) is out

@pytest.mark.parametrize("mode", [0, 1, 2])
def test_every_routed_launch_receives_the_bm_route_superblock_prefix(monkeypatch, mode):
    """The routed launch reads its BM-route prefix from the one route sort.

    A CPU control of the launch boundary only: a recording library stands in
    for the native call, so no CUDA arithmetic is claimed."""
    import dataclasses
    from types import SimpleNamespace

    seen = []

    class Recorder:
        BM = fe.BM

        def routed_fused_forward_fp4(self, *args):
            seen.append(args)

    monkeypatch.setattr(fe, "_ext", lambda: Recorder())
    monkeypatch.setattr(fe, "_sm_count", lambda index: 1)
    bundle = SimpleNamespace(device=torch.device("cuda", 0), experts=E, rows=I, codes_all=None,
                             init_all=None, has_init=None, scale_plane_all=None, scale_lut_all=None)
    fields = {f.name: None for f in dataclasses.fields(fe.FusedRoutedE2M1MoE) if f.init}
    fields.update(gate=bundle, up=bundle, down=bundle, tile_words_gate_up=1, tile_words_down=1,
                  slot_words_gate_up=1, slot_words_down=1, counters=torch.zeros(2, dtype=torch.int32))
    moe = fe.FusedRoutedE2M1MoE(**fields)
    ids = torch.tensor([[0, 3], [3, 1], [3, 3]], dtype=torch.int32)
    routing = rf._routing_tables(ids, torch.full(ids.shape, 0.5), E, torch.device("cpu"), (fe.BM,))
    out = torch.empty(0)
    moe._launch(mode, out, out, routing, a_row_mode=0, mul_weight=False, limit=float("inf"),
                out=out, counter=0)
    prefix = routing.superblocks(fe.BM)
    assert len(seen) == 1 and sum(arg is prefix for arg in seen[0]) == 1


# ----------------------------------------------------------------------------- GPU fixtures
def _encode(rows, cols, q256, seed):
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.export import encode_linear
    from tessera.manifest import BodyKind, ScalePlaneKind

    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(rows, cols, generator=g) * 0.02).cuda()
    return encode_linear(w, grid=tuple_grid(E2M1_GRID, 2), q256=q256, body=BodyKind.WINDOW,
                         scale_plane=ScalePlaneKind.LUT, window_bits=L).blob


def _ref_weight(blob, cut):
    """float64 ``[rows, cols]``: e2m1(code) * ue4m3(lut[nibble]), the global excluded."""
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.decode import _decode_window
    from tessera.lane_planes import lut_scale_bytes
    from tessera.unit_artifact import parse_unit_artifact

    unit = parse_unit_artifact(blob, device="cuda").unit
    steps, cols = unit.body_bits.shape
    n = 2 * steps
    r0, r1 = cut if cut is not None else (0, n)
    codes = _decode_window(unit, tuple_grid(E2M1_GRID, 2), torch.int64)
    nib = torch.stack([codes >> 4, codes & 15], dim=1).reshape(n, cols)[r0:r1]
    lut16 = lut_scale_bytes(unit.scale_lut, "cuda")
    idx = unit.scale_refine.cuda().reshape(n, cols // int(unit.half)).long()[r0:r1]
    sf = lut16[idx].view(torch.float8_e4m3fn).double().repeat_interleave(int(unit.half), dim=1)
    return E2M1.cuda()[nib] * sf


def _unit(blob, **cut):
    from tessera.compact_prep import parse_compact_wire, prepare_window_lut_compact

    return prepare_window_lut_compact(parse_compact_wire(blob, device="cuda", name="w"), device="cuda", **cut)


def _bundle(blobs, part, **cut):
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    axis = WindowUnitAxis(len(blobs), [part], family="e2m1")
    for e, b in enumerate(blobs):
        axis.put(part, e, _unit(b, **cut))
    s = axis.finish()[part]
    return prepare_grouped_window_gemm_from_soa(
        words_all=s["words"], table_all=s["table"], codes_all=s["codes"], native_all=s["native"],
        scale_all=s["scale"], runs_all=s["runs"], init_all=s["init"], has_init=s["has_init"],
        word_off=s["word_off"], tile_words=s["tile_words"], total_words=s["total_words"],
        run_off=s["run_off"], perm_all=s["perm"], rows=s["rows"], cols=s["cols"],
        experts=len(blobs), window_bits=s["window_bits"], family="e2m1",
        scale_plane_all=s["scale_plane"], scale_lut_all=s["scale_lut"], global_all=s["global_scale"])


@functools.lru_cache(maxsize=None)
def _blobs(q256):
    seed = 1000 * q256
    return ([_encode(I, H, q256, seed + e) for e in range(E)],
            [_encode(I, H, q256, seed + 100 + e) for e in range(E)],
            [_encode(H, I, q256, seed + 200 + e) for e in range(E)])


@functools.lru_cache(maxsize=None)
def _stack(q256, cut=None):
    """(gate, up, down bundles, per-expert float64 reference weights).  With
    ``cut`` it is a TP rank's shard: gate/up rows and down columns ``cut``
    (the down reference is then not built)."""
    gb, ub, db = _blobs(q256)
    if cut is None:
        return ((_bundle(gb, "gate_proj"), _bundle(ub, "up_proj"), _bundle(db, "down_proj")),
                ([_ref_weight(b, None) for b in gb], [_ref_weight(b, None) for b in ub],
                 [_ref_weight(b, None) for b in db]))
    return ((_bundle(gb, "gate_proj", rows=cut), _bundle(ub, "up_proj", rows=cut),
             _bundle(db, "down_proj", cols=cut)), None)


def _routing(seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.cat([torch.full((c,), e, dtype=torch.int64) for e, c in enumerate(COUNTS)])
    ids = ids[torch.randperm(ids.numel(), generator=g)].reshape(-1, TOP_K)
    rw = (torch.rand(ids.shape, generator=g) + 0.25).float()
    return ids.cuda(), rw.cuda()


def _x(rows, cols, kind, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "random":
        return torch.randn(rows, cols, generator=g).to(torch.bfloat16).cuda()
    x = torch.zeros(rows, cols, dtype=torch.bfloat16)
    k = torch.randint(0, cols, (rows,), generator=g)
    v = (torch.rand(rows, generator=g) * 3 + 0.5) * torch.where(torch.rand(rows, generator=g) < 0.5, -1.0, 1.0)
    x[torch.arange(rows), k] = v.to(torch.bfloat16)
    return x.cuda()


def _gs(x):
    return 448.0 * 6.0 / max(float(x.float().abs().max()), 1e-12)


def _a_deq(x, gs):
    """The activation the kernel multiplies: ``scaled_fp4_quant(x, gs)`` dequantised."""
    from tessera.kernel_a4 import a4_quantize_activation

    codes, sfa = a4_quantize_activation(x, torch.tensor(gs, dtype=torch.float32, device="cuda"))
    c = codes.to(torch.int64)
    nib = torch.stack([c & 15, c >> 4], dim=2).reshape(c.shape[0], -1)
    return E2M1.cuda()[nib] * sfa.view(torch.float8_e4m3fn).double().repeat_interleave(16, dim=1)


def _per_expert(w, a, expert_of_row):
    """float64 ``(a_r @ w_e(r).T, |a_r| @ |w_e(r)|.T)`` per row ``r``."""
    acc = torch.zeros(a.shape[0], w[0].shape[0], dtype=torch.float64, device="cuda")
    absacc = torch.zeros_like(acc)
    for e in range(len(w)):
        sel = (expert_of_row == e).nonzero().reshape(-1)
        acc[sel] = a[sel] @ w[e].T
        absacc[sel] = a[sel].abs() @ w[e].abs().T
    return acc, absacc


def _ulp(v):
    return torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(2.0 ** -126))) - 7)


def _check(got, ref, bound, exact, what):
    """``exact``: the reference's one rounding sequence, bit for bit; else
    within one bf16 rounding plus the accumulation ``bound``."""
    g = got.double()
    if exact:
        want = ref.float().to(torch.bfloat16).double()
        bad = int((g != want).sum())
        assert bad == 0, f"{what}: {bad} of {g.numel()} differ"
        return
    err = (g - ref).abs()
    tol = _ulp(ref) + bound * (1 + 2.0 ** -7)
    bad = int((err > tol).sum())
    assert bad == 0, f"{what}: {bad} of {g.numel()} exceed the bound (max err/tol {float((err / tol).max()):.3f})"


def _moe(q256, cut=None, gs13=1.0, gs2=1.0):
    (gate, up, down), _ = _stack(q256, cut)
    return fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=gs13, gs2=gs2)


# ----------------------------------------------------------------------------- the routed launches
@gpu
@pytest.mark.parametrize("kind", ["onehot", "random"])
@pytest.mark.parametrize("q256", Q256)
def test_gate_up_against_the_decode(q256, kind):
    ids, rw = _routing(q256)
    x = _x(ids.shape[0], H, kind, q256)
    gs = _gs(x)
    moe = _moe(q256, gs13=gs)
    out = moe.gate_up(x, ids, rw)
    torch.cuda.synchronize()
    _, (wg, wu, _wd) = _stack(q256)
    a = _a_deq(x, gs)
    flat = ids.reshape(-1)
    tok = torch.arange(flat.numel(), device="cuda") // TOP_K
    o = out.reshape(-1, 2 * I)
    for half, (w, bundle) in enumerate(((wg, moe.gate), (wu, moe.up))):
        acc, absacc = _per_expert(w, a[tok], flat)
        ratio = (bundle.global_all / torch.tensor(gs, dtype=torch.float32, device="cuda"))[flat].unsqueeze(1)
        exact = kind == "onehot"
        ref = (acc.float() * ratio).double() if exact else acc * ratio.double()
        _check(o[:, half * I:(half + 1) * I], ref, absacc * ratio.double() * H * 2.0 ** -23, exact,
               f"{'gate' if half == 0 else 'up'} q256={q256}")


@gpu
@pytest.mark.parametrize("q256, cut", [(448, (512, I)), (512, (I // 2, I))])
def test_a_rank_cut_is_the_whole_units_rows_and_columns(q256, cut):
    """A TP rank holds rows ``cut`` of gate and up, entered mid-stream from
    the carried state, and columns ``cut`` of down.  Its route-preserved
    gate/up output is the whole unit's rows ``cut``, bit for bit; its down
    routes are the decode's columns ``cut`` within their bound.  A mixed-rate
    unit cuts its columns only on 256-column superblocks, so at q448 the cut
    starts at 512, not at TP2's I / 2 = 640; the uniform q512 takes TP2's."""
    r0, r1 = cut
    w = r1 - r0
    ids, rw = _routing(q256 + 1)
    x = _x(ids.shape[0], H, "random", q256 + 1)
    whole = _moe(q256, gs13=_gs(x)).gate_up(x, ids, rw)
    part_moe = _moe(q256, cut=cut, gs13=_gs(x))
    assert bool(part_moe.gate.has_init.any()), "the cut must start mid-stream"
    part = part_moe.gate_up(x, ids, rw)
    torch.cuda.synchronize()
    assert torch.equal(part[..., :w].view(torch.int16), whole[..., r0:r1].view(torch.int16))
    assert torch.equal(part[..., w:].view(torch.int16), whole[..., I + r0:I + r1].view(torch.int16))

    xa = _x(ids.numel(), w, "random", q256 + 6)
    gs2 = _gs(xa)
    moe = _moe(q256, cut=cut, gs2=gs2)
    out = moe.down_routes(xa, ids, rw)
    torch.cuda.synchronize()
    _, (_, _, wd) = _stack(q256)
    flat = ids.reshape(-1)
    ratio = (moe.down.global_all.double() / gs2)[flat].unsqueeze(1) * rw.reshape(-1, 1).double()
    ref, bound = _down_ref([d[:, r0:r1] for d in wd], _a_deq(xa, gs2), flat, ratio, k=w)
    _reduced_check(out, ref, bound, ids.shape[0], f"down cols {cut} q256={q256}")


def _mode0(moe, x, ids, rw):
    """The gate/up launch with the SwiGLU epilogue into route-sorted rows."""
    routing = moe._routing(ids, rw)
    xq, sfa = moe._quantized(x, moe.gs13)
    act = torch.empty((routing.routes, I), dtype=torch.bfloat16, device="cuda")
    moe._launch(0, xq, sfa, routing, a_row_mode=0, mul_weight=False, limit=float("inf"), out=act, counter=0)
    return act, routing


@gpu
@pytest.mark.parametrize("q256", [128, 448, 1024])
def test_the_swiglu_epilogue_is_the_silu_of_its_own_gate_up(q256):
    ids, rw = _routing(q256 + 2)
    x = _x(ids.shape[0], H, "random", q256 + 2)
    moe = _moe(q256, gs13=_gs(x))
    gu = moe.gate_up(x, ids, rw).reshape(-1, 2 * I).float()
    act, routing = _mode0(moe, x, ids, rw)
    torch.cuda.synchronize()
    g, u = gu[:, :I], gu[:, I:]
    want = ((g / (1.0 + torch.exp(-g))) * u).to(torch.bfloat16)[routing.flat_sorted.long()]
    d = (act.float() - want.float()).abs()
    assert bool((d <= _ulp(want.double()).float()).all()), float(d.max())


def _down_ref(wd, a, experts_of_row, scale, k=I):
    acc, absacc = _per_expert(wd, a, experts_of_row)
    return acc * scale, absacc * scale * k * 2.0 ** -23


def _reduced_check(out, route_ref, route_bound, tokens, what):
    """``out[t] = bf16(sum_j bf16(y[t, j]))`` in fixed order: within the
    token's rounding plus each route's rounding and bound."""
    r = route_ref.reshape(tokens, TOP_K, -1)
    b = route_bound.reshape(tokens, TOP_K, -1)
    ref = r.sum(1)
    tol = _ulp(ref) + (_ulp(r) + b * (1 + 2.0 ** -7)).sum(1)
    err = (out.double() - ref).abs()
    bad = int((err > tol).sum())
    assert bad == 0, f"{what}: {bad} exceed (max err/tol {float((err / tol).max()):.3f})"


@gpu
@pytest.mark.parametrize("q256", [128, 448, 960])
def test_down_routes_against_the_decode(q256):
    ids, rw = _routing(q256 + 3)
    xa = _x(ids.numel(), I, "random", q256 + 3)
    gs2 = _gs(xa)
    moe = _moe(q256, gs2=gs2)
    out = moe.down_routes(xa, ids, rw)
    torch.cuda.synchronize()
    _, (_, _, wd) = _stack(q256)
    flat = ids.reshape(-1)
    ratio = (moe.down.global_all.double() / gs2)[flat].unsqueeze(1) * rw.reshape(-1, 1).double()
    ref, bound = _down_ref(wd, _a_deq(xa, gs2), flat, ratio)
    _reduced_check(out, ref, bound, ids.shape[0], f"down q256={q256}")


@gpu
@pytest.mark.parametrize("q256", [448, 1024])
def test_the_served_chain_down_reads_the_sorted_activation(q256):
    """``__call__``: gate/up with SwiGLU into sorted rows, re-quantised at
    ``gs2``, down at A row = sorted position, weighted, reduced per token --
    checked on the exact activation the down launch consumes."""
    ids, rw = _routing(q256 + 4)
    x = _x(ids.shape[0], H, "random", q256 + 4)
    probe = _moe(q256, gs13=_gs(x))
    act, routing = _mode0(probe, x, ids, rw)
    gs2 = _gs(act)
    moe = _moe(q256, gs13=_gs(x), gs2=gs2)
    out = moe(x, ids, rw)
    torch.cuda.synchronize()
    _, (_, _, wd) = _stack(q256)
    flat_sorted = routing.flat_sorted.long()
    expert_sorted = ids.reshape(-1)[flat_sorted]
    ratio = ((moe.down.global_all.double() / gs2)[expert_sorted] * rw.reshape(-1)[flat_sorted].double()).unsqueeze(1)
    ref_s, bound_s = _down_ref(wd, _a_deq(act, gs2), expert_sorted, ratio)
    ref = torch.empty_like(ref_s)
    bound = torch.empty_like(bound_s)
    ref[flat_sorted], bound[flat_sorted] = ref_s, bound_s
    _reduced_check(out, ref, bound, ids.shape[0], f"chain q256={q256}")


@gpu
@pytest.mark.parametrize("q256", [128, 448, 960, 1024])
def test_graph_replay_and_a_second_run_are_bitwise_eager(q256):
    ids, rw = _routing(q256 + 5)
    x = _x(ids.shape[0], H, "random", q256 + 5)
    moe = _moe(q256, gs13=_gs(x), gs2=4.0)
    eager = moe(x, ids, rw)
    again = moe(x, ids, rw)
    torch.cuda.synchronize()
    assert torch.equal(eager.view(torch.int16), again.view(torch.int16))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        moe(x, ids, rw)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = moe(x, ids, rw)
    for _ in range(2):
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured.view(torch.int16), eager.view(torch.int16))


# ----------------------------------------------------------------------------- the dense identity
@gpu
@pytest.mark.parametrize("kind", ["onehot", "random"])
@pytest.mark.parametrize("m", [1, 7, 100, 300])
def test_dense_forward_against_the_decode(m, kind):
    """A down unit as a dense Linear: unsplit, a middle split and the cap
    (every item two chunks), and a graph replay of each."""
    _, _, db = _blobs(448)
    w = _ref_weight(db[0], None)
    x = _x(m, I, kind, m)
    gs = _gs(x)
    role = fe.prepare_dense_role(_unit(db[0]), gs)
    a = _a_deq(x, gs)
    exact = kind == "onehot"
    ref = (a @ w.T).float().mul(role.ratio[0]).double() if exact else (a @ w.T) * float(role.ratio[0])
    bound = (a.abs() @ w.abs().T) * float(role.ratio[0]) * I * 2.0 ** -23
    for k_split in (1, 3, fe.dense_split_max(I)):
        out = fe.dense_forward(role, x, k_split=k_split)
        from tessera.kernel_a4 import a4_quantize_activation
        packed, scales = a4_quantize_activation(x, role.gs)
        quantized_out = fe.dense_forward_quantized(role, packed, scales, k_split=k_split)
        assert torch.equal(out.view(torch.int16), quantized_out.view(torch.int16))
        torch.cuda.synchronize()
        _check(out, ref, bound, exact, f"dense M={m} S={k_split}")
        captured = torch.empty_like(out)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fe.dense_forward(role, x, k_split=k_split, out=captured)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fe.dense_forward(role, x, k_split=k_split, out=captured)
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured.view(torch.int16), out.view(torch.int16)), k_split


@gpu
@pytest.mark.parametrize("kind", ["onehot", "random"])
@pytest.mark.parametrize("rows", [32, 128, 384])
def test_dense_rows_that_end_inside_a_block(rows, kind):
    """A projection whose rows end inside the last 256-row block: the launch
    decodes the whole block from the wire's padded tile, and every row it
    writes is the projection's own -- the rest of ``out`` and of the next
    row's columns are untouched (``out`` is a column slice of a wider
    buffer, filled with a sentinel)."""
    blob = _encode(rows, H, 448, 7000 + rows)
    w = _ref_weight(blob, None)
    cap = fe.dense_split_max(H)
    for m in (1, 100):
        x = _x(m, H, kind, rows + m)
        gs = _gs(x)
        role = fe.prepare_dense_role(_unit(blob), gs)
        a = _a_deq(x, gs)
        exact = kind == "onehot"
        ref = (a @ w.T).float().mul(role.ratio[0]).double() if exact else (a @ w.T) * float(role.ratio[0])
        bound = (a.abs() @ w.abs().T) * float(role.ratio[0]) * H * 2.0 ** -23
        for k_split in (1, cap):
            wide = torch.full((m, rows + 64), -7.0, dtype=torch.bfloat16, device="cuda")
            out = wide[:, :rows]
            fe.dense_forward(role, x, k_split=k_split, out=out)
            torch.cuda.synchronize()
            _check(out, ref, bound, exact, f"dense rows={rows} M={m} S={k_split}")
            assert bool((wide[:, rows:] == -7.0).all()), f"rows={rows} S={k_split} wrote past its rows"
            captured = torch.full_like(wide, -7.0)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fe.dense_forward(role, x, k_split=k_split, out=captured[:, :rows])
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fe.dense_forward(role, x, k_split=k_split, out=captured[:, :rows])
            captured.fill_(-7.0)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured.view(torch.int16), wide.view(torch.int16)), (rows, k_split)


@gpu
@pytest.mark.parametrize("cut", [(0, 128), (256, 384)])
def test_a_dense_row_cut_is_the_whole_units_rows(cut):
    """A column-parallel dense module's rank holds a row cut of the unit (the
    second from a carried start state): its output is the whole unit's rows
    of the cut bit for bit, one-hot and random, unsplit and at the cap."""
    _, _, db = _blobs(448)
    cap = fe.dense_split_max(I)
    for kind in ("onehot", "random"):
        x = _x(100, I, kind, 9000 + cut[0])
        gs = _gs(x)
        whole = fe.prepare_dense_role(_unit(db[0]), gs)
        part = fe.prepare_dense_role(_unit(db[0], rows=cut), gs)
        for k_split in (1, cap):
            want = fe.dense_forward(whole, x, k_split=k_split)[:, cut[0]:cut[1]].contiguous()
            got = fe.dense_forward(part, x, k_split=k_split)
            torch.cuda.synchronize()
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (cut, kind, k_split)


@gpu
def test_a_split_past_the_cap_is_refused_by_name():
    """The host wrapper and the library each refuse a split that leaves an
    item one K chunk (a descriptor slot could be rewritten before it is read)."""
    from tessera.kernel_a4 import a4_quantize_activation

    _, _, db = _blobs(448)
    role = fe.prepare_dense_role(_unit(db[0]), 1.0)
    x = _x(8, I, "random", 0)
    cap = fe.dense_split_max(I)
    with pytest.raises(GrammarError, match="two K chunks"):
        fe.dense_forward(role, x, k_split=cap + 1)
    codes, sfa = a4_quantize_activation(x, role.gs)
    out = torch.empty(8, H, dtype=torch.bfloat16, device="cuda")
    partial = torch.empty((cap + 1) * 8 * H, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="two K chunks"):
        fe._ext().dense_forward_fp4(codes, sfa.view(torch.uint8), role.words, role.codes, role.init,
                                    role.has_init, role.plane, role.lut, role.ratio, role.runs, role.desc,
                                    H, role.tile_words, role.slot_words,
                                    torch.zeros(1, dtype=torch.int32, device="cuda"), cap + 1, partial, out, 1)


# ----------------------------------------------------------------------------- refusals
@gpu
def test_the_stack_refusals_name_their_reason(monkeypatch):
    (gate, up, down), _ = _stack(448)
    assert fe.fused_routed_e2m1_supported(gate, up, down) is None
    assert "family" in fe.fused_routed_e2m1_supported(
        gate, up, _replace(down, family="e4m3"))
    assert "window_bits" in fe.fused_routed_e2m1_supported(
        gate, _replace(up, window_bits=12), down)
    monkeypatch.setenv(fe.ENV_TOGGLE_E2M1, "0")
    assert "disabled" in fe.fused_routed_e2m1_supported(gate, up, down)
    monkeypatch.delenv(fe.ENV_TOGGLE_E2M1)
    _, _, db = _blobs(448)
    unit = _replace(_unit(db[0]), rows=48)
    assert "multiple of 32" in fe.dense_role_reason(unit)
    with pytest.raises(GrammarError, match="multiple of 32"):
        fe.prepare_dense_role(unit, 1.0)
    with pytest.raises(GrammarError, match="one static scalar"):
        fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=torch.ones(2), gs2=1.0)
    with pytest.raises(GrammarError, match="finite positive"):
        fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=0.0, gs2=1.0)
    with pytest.raises(GrammarError, match="silu"):
        fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=1.0, gs2=1.0, activation="gelu")


def _replace(bundle, **changes):
    import dataclasses

    return dataclasses.replace(bundle, **changes)


# ----------------------------------------------------------------------------- opt-in 128-row cross-M reuse (#1344)


def test_routed_work_list_uses_the_selected_width(monkeypatch):
    from types import SimpleNamespace

    moe = SimpleNamespace(experts=4, device=torch.device("cpu"))
    ids = torch.tensor([1] * 128 + [3] * 129).reshape(-1, 1)
    weights = torch.ones_like(ids, dtype=torch.float32)
    monkeypatch.delenv(fe.CROSS_M_ENV, raising=False)
    for width, prefix in ((64, [0, 0, 2, 2, 5]), (128, [0, 0, 1, 1, 3])):
        routing = fe.FusedRoutedE2M1MoE._routing(moe, ids, weights)
        assert routing.superblocks(width).tolist() == prefix
        monkeypatch.setenv(fe.CROSS_M_ENV, "1")
    monkeypatch.setenv(fe.CROSS_M_ENV, "auto")
    with pytest.raises(GrammarError, match=fe.CROSS_M_ENV):
        fe.FusedRoutedE2M1MoE._routing(moe, ids, weights)


def test_cold_wide_library_refuses_graph_capture(monkeypatch):
    monkeypatch.setenv(fe.CROSS_M_ENV, "1")
    monkeypatch.setattr(fe, "_WIDE_LIB", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(fe, "build_library", lambda *args: pytest.fail("JIT started during graph capture"))
    with pytest.raises(GrammarError, match="before CUDA graph capture"):
        fe._ext()


@gpu
def test_wide_shared_memory_fits_the_device(monkeypatch):
    monkeypatch.setenv(fe.CROSS_M_ENV, "1")
    lib = fe._ext()
    assert (lib.BM, lib.THREADS) == (128, 768)
    for mode in (0, 1, 2):
        for sw in range(4, fe.SLOT_WORDS_MAX + 1, 4):
            need = lib.smem_bytes(mode, sw)
            assert need == fe.smem_bytes(mode, sw)
            assert need <= lib.max_dynamic_smem_bytes(torch.cuda.current_device())


@gpu
@pytest.mark.parametrize("q256", range(128, 1025, 64))
def test_dense_claims_and_encoded_output(monkeypatch, q256):
    import math
    from tessera.kernel_a4 import a4_quantize_activation

    monkeypatch.setenv(fe.CROSS_M_ENV, "1")
    wide = fe._ext().dense_forward_fp4
    # Exercise every pure and adjacent rate. The second rank starts within a wire tile.
    cut = (256, 544) if q256 % 128 else None
    cols = 320 if q256 == 512 else 512
    blob = _encode(576, cols, q256, q256)
    weight = _ref_weight(blob, cut)
    for m in ((1, 17, 64, 65, 128, 129, 2049, 8192) if q256 == 448 else (129,)):
        x = _x(m, cols, "onehot", q256 + m)
        gs = _gs(x)
        role = fe.prepare_dense_role(_unit(blob, **({"rows": cut} if cut else {})), gs)
        assert int(role.has_init.item()) == int(cut is not None)
        packed, scales = a4_quantize_activation(x, role.gs)
        a = _a_deq(x, gs)
        # Only one product contributes per row. Gather it without a dense FP64 GEMM.
        col = a.abs().argmax(1)
        ref = (weight[:, col].T * a.gather(1, col[:, None])).float().mul(role.ratio).bfloat16()
        for split in (1, min(3, fe.dense_split_max(cols))):
            monkeypatch.setenv(fe.CROSS_M_ENV, "0")
            base = fe.dense_forward_quantized(role, packed, scales, k_split=split)
            monkeypatch.setenv(fe.CROSS_M_ENV, "1")
            backing = torch.full((m, role.rows + 32), -7., dtype=torch.bfloat16, device=x.device)
            got = fe.dense_forward_quantized(role, packed, scales, k_split=split, out=backing[:, :role.rows])
            assert torch.equal(got.view(torch.int16), base.view(torch.int16))
            assert torch.equal(got, ref)
            assert (backing[:, role.rows:] == -7.).all()
            if m != 129:
                continue
            # Each persistent CTA claims one terminal item. Each work item decodes
            # one B tile per K chunk for all its M rows.
            counter = torch.zeros(1, dtype=torch.int32, device=x.device)
            partial = torch.empty(split * m * role.rows, device=x.device)
            grid = 1
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                counter.zero_()
                wide(packed, scales.view(torch.uint8), role.words, role.codes, role.init, role.has_init,
                     role.plane, role.lut, role.ratio, role.runs, role.desc, role.rows, role.tile_words,
                     role.slot_words, counter, split, partial, got, grid)
            for _ in range(2):
                got.fill_(float("nan"))
                graph.replay()
                assert counter.item() == grid + math.ceil(m / 128) * math.ceil(role.rows / 256) * split
                assert torch.equal(got.view(torch.int16), base.view(torch.int16))


@gpu
def test_routed_claims_and_graph_replay(monkeypatch):
    blobs = [_encode(256, 256, 960, seed) for seed in (11, 12, 13)]
    gate = _bundle(blobs, "gate_proj")
    up = _bundle(blobs[::-1], "up_proj")
    down = _bundle(blobs, "down_proj")
    # Expert counts: e0=133 (3/2 items), e1=100 (2/1 items, 65-127 tail), e2=129 (3/2 items).
    x = _x(181, 256, "random", 40)
    moe = fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=_gs(x), gs2=512.)
    ids = torch.tensor([[0, 2]] * 129 + [[1, 1]] * 50 + [[0, 0], [0, 0]], device=x.device)
    rw = torch.linspace(.25, 1., ids.numel(), device=x.device).reshape_as(ids)
    grid = torch.cuda.get_device_properties(x.device).multi_processor_count
    for run, counter, nblocks in ((lambda: moe.gate_up(x, ids, rw), 0, 2),
                                  (lambda: moe(x, ids, rw, swiglu_limit=1.), 1, 1)):
        monkeypatch.setenv(fe.CROSS_M_ENV, "0")
        baseline = run()
        assert moe.counters[counter].item() == grid + 8 * nblocks
        monkeypatch.setenv(fe.CROSS_M_ENV, "1")
        eager = run()
        assert moe.counters[counter].item() == grid + 5 * nblocks
        assert torch.equal(eager.view(torch.int16), baseline.view(torch.int16))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for _ in range(2):
            captured.fill_(float("nan"))
            graph.replay()
            assert torch.equal(captured.view(torch.int16), baseline.view(torch.int16))


@gpu
def test_native_launch_refuses_a_short_word_slot(monkeypatch):
    monkeypatch.delenv(fe.CROSS_M_ENV, raising=False)
    # An empty M exercises host admission without decoding a weight.
    role = fe.prepare_dense_role(_unit(_encode(32, 256, 1024, 1344)), 1.)
    codes = torch.empty(0, role.cols // 2, device="cuda", dtype=torch.uint8)
    scales = torch.empty(0, role.cols // 16, device="cuda", dtype=torch.uint8)
    out = torch.empty(0, role.rows, device="cuda", dtype=torch.bfloat16)
    counter = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="slot_words"):
        fe._ext().dense_forward_fp4(codes, scales, role.words, role.codes, role.init, role.has_init,
                                    role.plane, role.lut, role.ratio, role.runs, role.desc, role.rows,
                                    role.tile_words, 4, counter, 1, torch.empty(0, device="cuda"), out, 1)
