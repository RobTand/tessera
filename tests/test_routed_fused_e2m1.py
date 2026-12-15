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

from routed_fused_e2m1_support import _a_deq, _encode, _ref_weight, _ulp, _unit


def _sm121() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)


gpu = pytest.mark.skipif(not _sm121(), reason="the block-scaled FP4 instruction is sm_121a")

E, H, I = 4, 512, 1280
COUNTS = [1, 37, 64, 130]          # a single route, partial and whole superblocks
TOP_K = 2
#: q256 128 (rate 1), 448 (rates 3/4), 512 (rate 4), 960 (7/8), 1024 (rate
#: 8): both one-run extremes, an even rate, and two two-run tables, one at
#: the largest slot.
Q256 = [128, 448, 512, 960, 1024]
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

    compiled = SimpleNamespace(**dict(fe.library_abi(0), SHARED_TABLE_LAYOUT=rf.SHARED_TABLE_LAYOUT))
    builds, loads = [], []

    def compile_boundary(**kwargs):
        loads.append(kwargs)
        return compiled

    def build_boundary(module, source_module, compile_fn):
        builds.append((module, source_module))
        return compile_fn("routed_fused_window.cu", f"owner-build/{module}", "sm_121", False)

    monkeypatch.setattr(cpp_extension, "load", compile_boundary)
    monkeypatch.setattr(fe, "build_library", build_boundary)
    monkeypatch.setattr(fe, "_load", fe.device_cache(fe._load.__wrapped__))
    monkeypatch.setattr(fe, "_LIB", None)
    monkeypatch.setattr(fe, "_LIB_PREFETCH", None)
    return compiled, builds, loads


@pytest.mark.parametrize("arm", [0, 4])
@pytest.mark.parametrize("value_prefetch", ["0", "4"])
def test_extension_consumer_freezes_distinct_compiled_arm(monkeypatch, extension_boundary, arm, value_prefetch):
    compiled, builds, loads = extension_boundary
    compiled.A_PREFETCH = arm
    monkeypatch.setenv(fe.PREFETCH_ENV, str(arm))
    monkeypatch.setenv("TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH", value_prefetch)
    assert fe._ext() is compiled
    module = fe.MODULE_NAME + ("_apf4" if arm else "")
    assert builds == [(module, fe.MODULE_NAME_VALUE)]
    assert loads[0]["name"] == module and loads[0]["build_directory"] == f"owner-build/{module}"
    flags = loads[0]["extra_cuda_cflags"]
    assert "-DTESSERA_ROUTED_FUSED_FP4=1" in flags
    assert [f for f in flags if "FP4_A_PREFETCH" in f] == (
        ["-DTESSERA_ROUTED_FUSED_FP4_A_PREFETCH=4"] if arm else [])
    assert fe._ext() is compiled and len(builds) == len(loads) == 1
    monkeypatch.setenv(fe.PREFETCH_ENV, str(4 if arm == 0 else 0))
    with pytest.raises(GrammarError, match="changed after"):
        fe._ext()
    assert len(builds) == len(loads) == 1


@pytest.mark.parametrize("field,value", [("A_PREFETCH", 4), ("BK", 32), ("BM_T2", 16), ("FAMILY_FP4", False),
                                         ("TAIL_TUPLES", 256), ("MAX_SCALE_SHIFT", None)])
def test_extension_consumer_refuses_incompatible_binary(monkeypatch, extension_boundary, field, value):
    compiled, builds, loads = extension_boundary
    monkeypatch.setenv(fe.PREFETCH_ENV, "0")
    setattr(compiled, field, value)
    with pytest.raises(GrammarError, match=f"built with {field}"):
        fe._ext()
    assert fe._load.cache_info().currsize == 0 and len(builds) == len(loads) == 1


def test_extension_consumer_refuses_missing_bm_t2(monkeypatch, extension_boundary):
    compiled, builds, loads = extension_boundary
    monkeypatch.setenv(fe.PREFETCH_ENV, "0")
    delattr(compiled, "BM_T2")
    with pytest.raises(GrammarError, match="built with BM_T2"):
        fe._ext()
    assert fe._load.cache_info().currsize == 0 and len(builds) == len(loads) == 1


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


def test_only_block_scaled_mma_libraries_take_the_architecture_specific_target():
    base = rf._cflags("sm_121", True, True)
    assert not any("FP4" in f for f in base) and "arch=compute_121a,code=sm_121a" in base
    assert "arch=compute_121,code=sm_121" in rf._cflags("sm_121", True)
    fp4 = rf._cflags("sm_121", False, False, True)
    assert "-DTESSERA_ROUTED_FUSED_FP4=1" in fp4 and any("sm_121a" in f for f in fp4)





@pytest.mark.parametrize("field", ["packed", "scales", "k_split"])
def test_prequantized_dense_input_refuses_wrong_layout_before_native_launch(field):
    from resident_tensor_protocol_support import _e2m1_role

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
    from resident_tensor_protocol_support import _e2m1_role

    role, _tensors = _e2m1_role(1)
    packed = torch.empty((0, role.cols // 2), dtype=torch.uint8)
    scales = torch.empty((0, role.cols // 16), dtype=torch.uint8)
    backing = torch.empty((0, role.rows + 32), dtype=torch.bfloat16)
    out = backing[:, :role.rows]
    assert fe.dense_forward_quantized(role, packed, scales, out=out) is out


def test_empty_bf16_dense_input_checks_the_output_view():
    from resident_tensor_protocol_support import _e2m1_role

    role, _ = _e2m1_role(1)
    x = torch.empty((0, role.cols), dtype=torch.bfloat16)
    out = torch.empty((0, role.rows + 4), dtype=x.dtype)
    view = out[:, :role.rows]
    assert fe.dense_forward(role, x, out=view) is view
    with pytest.raises(GrammarError, match="out"):
        fe.dense_forward(role, x, out=out)
    with pytest.raises(GrammarError, match="device"):
        fe.dense_forward(role, x.to("meta"))


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_every_routed_launch_receives_the_bm_route_superblock_prefix(monkeypatch, mode):
    """The routed launch reads its BM-route prefix from the one route sort.

    A CPU control of the launch boundary only: a recording library stands in
    for the native call, so no CUDA arithmetic is claimed."""
    import dataclasses
    from types import SimpleNamespace

    seen = []

    class Recorder:
        def routed_fused_forward_fp4(self, *args):
            seen.append(args)

    monkeypatch.setattr(fe, "_ext", lambda: Recorder())
    monkeypatch.setattr(fe, "_sm_count", lambda index: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    bundle = SimpleNamespace(device=torch.device("cpu"), experts=E, rows=I)
    operands = fe._E2M1Operands(*(torch.empty(0) for _ in dataclasses.fields(fe._E2M1Operands)))
    fields = {f.name: None for f in dataclasses.fields(fe.FusedRoutedE2M1MoE) if f.init}
    fields.update(gate=bundle, up=bundle, down=bundle, classes=(fe._E2M1Class(0, E, *(operands,) * 3, *(1,) * 6),))
    moe = fe.FusedRoutedE2M1MoE(**fields)
    ids = torch.tensor([[0, 3], [3, 1], [3, 3]], dtype=torch.int32)
    routing = rf._routing_tables(ids, torch.full(ids.shape, 0.5), E, torch.device("cpu"), (fe.BM,))
    out = torch.empty(0)
    moe._launch(mode, out, out, routing, a_row_mode=0, mul_weight=False, limit=float("inf"),
                out=out)
    prefix = routing.superblocks(fe.BM)
    assert len(seen) == 1 and sum(arg is prefix for arg in seen[0]) == 1


def test_zero_routes_project_nothing_and_still_write_the_token_sums(monkeypatch):
    """tessera#2639: at ``top_k == 0`` no route exists, yet ``__call__``,
    ``gate_up`` and ``down_routes`` quantized zero rows for the down or
    gate/up launch.  vLLM's quantizer can leave a sticky CUDA error on an empty
    grid (``native_ops.native_fp8_quant``).  A CPU control of the launch
    boundary only: recorders stand in for the quantizer, the launch and
    ``token_sum``, so no CUDA arithmetic is claimed."""
    import dataclasses
    from types import SimpleNamespace

    projected, summed = [], []

    class Library:
        def token_sum(self, routed, out, top_k):
            summed.append((tuple(routed.shape), tuple(out.shape), top_k))

    monkeypatch.setattr(fe, "_ext", lambda: Library())
    monkeypatch.setattr(fe.FusedRoutedE2M1MoE, "_quantized", lambda self, x, gs: projected.append(x) or (x, x))
    monkeypatch.setattr(fe.FusedRoutedE2M1MoE, "_launch", lambda self, *args, **kwargs: projected.append(args))
    cpu = torch.device("cpu")
    operands = fe._E2M1Operands(*(torch.empty(0) for _ in dataclasses.fields(fe._E2M1Operands)))
    fields = {f.name: None for f in dataclasses.fields(fe.FusedRoutedE2M1MoE) if f.init}
    fields.update(gate=SimpleNamespace(device=cpu, experts=E, rows=I, cols=H),
                  up=SimpleNamespace(device=cpu, experts=E, rows=I, cols=H),
                  down=SimpleNamespace(device=cpu, experts=E, rows=H, cols=I),
                  classes=(fe._E2M1Class(0, E, *(operands,) * 3, *(1,) * 6),),
                  activation="silu", two_term_act=False)
    moe = fe.FusedRoutedE2M1MoE(**fields)
    tokens = 4
    ids, weights = torch.empty((tokens, 0), dtype=torch.int32), torch.empty((tokens, 0))
    x = torch.zeros(tokens, H, dtype=torch.bfloat16)
    assert moe(x, ids, weights).shape == (tokens, H)
    assert moe.gate_up(x, ids, weights).shape == (tokens, 0, 2 * I)
    assert moe.down_routes(torch.zeros(0, I, dtype=torch.bfloat16), ids, weights).shape == (tokens, H)
    assert projected == []
    assert summed == [((0, H), (tokens, H), 0)] * 2


def test_routed_owner_retires_counters_and_allocates_private_launch_counter(monkeypatch):
    """FusedRoutedE2M1MoE holds no persistent counter table; each launch allocates its own."""
    import dataclasses
    import inspect
    from types import SimpleNamespace

    assert "counters" not in {f.name for f in dataclasses.fields(fe.FusedRoutedE2M1MoE)}
    assert "counter" not in inspect.signature(fe.FusedRoutedE2M1MoE._launch).parameters
    seen = []

    class Recorder:
        def routed_fused_forward_fp4(self, *args):
            seen.append(args)

    monkeypatch.setattr(fe, "_ext", lambda: Recorder())
    monkeypatch.setattr(fe, "_sm_count", lambda index: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    bundle = SimpleNamespace(device=torch.device("cpu"), experts=E, rows=I)
    operands = fe._E2M1Operands(*(torch.empty(0) for _ in dataclasses.fields(fe._E2M1Operands)))
    fields = {f.name: None for f in dataclasses.fields(fe.FusedRoutedE2M1MoE) if f.init}
    fields.update(gate=bundle, up=bundle, down=bundle, classes=(fe._E2M1Class(0, E, *(operands,) * 3, *(1,) * 6),),
                  gs13=torch.tensor(2.0), gs2=torch.tensor(4.0))
    moe = fe.FusedRoutedE2M1MoE(**fields)
    assert not hasattr(moe, "counters")
    tables = dict(moe.named_tables())
    assert "routed_fused.counters" not in tables
    assert tables["routed_fused.gs13"] is moe.gs13
    assert tables["routed_fused.gs2"] is moe.gs2
    ids = torch.tensor([[0, 3], [3, 1]], dtype=torch.int32)
    routing = rf._routing_tables(ids, torch.full(ids.shape, 0.5), E, torch.device("cpu"), (fe.BM,))
    out = torch.empty(0)
    for _ in range(2):
        moe._launch(0, out, out, routing, a_row_mode=0, mul_weight=False, limit=float("inf"),
                    out=out)
    slots = [call[29] for call in seen]
    assert len(slots) == 2 and slots[0].data_ptr() != slots[1].data_ptr()
    for slot in slots:
        assert slot.shape == (1,) and slot.dtype == torch.int32
        assert slot.device == moe.device and int(slot.item()) == 0


def test_class_launches_after_the_lead_are_programmatic_dependents(monkeypatch):
    """Each class launch after the lead starts as a programmatic dependent of the one before it,
    so its CTAs take the SMs the previous class leaves idle (tessera#2734); one class launches
    plainly. A CPU control of the launch boundary: a recording library stands in for the native call."""
    import dataclasses
    from types import SimpleNamespace
    from tessera.routed_class_dispatch import _make_dispatch_resources

    seen = []

    class Recorder:
        def routed_fused_forward_fp4(self, *args):
            seen.append(args)

    monkeypatch.setattr(fe, "_ext", lambda: Recorder())
    monkeypatch.setattr(fe, "_sm_count", lambda index: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    bundle = SimpleNamespace(device=torch.device("cpu"), experts=E, rows=I)
    operands = fe._E2M1Operands(*(torch.zeros(E) for _ in dataclasses.fields(fe._E2M1Operands)))
    def owner(bounds):
        classes = tuple(fe._E2M1Class(s, e, *(operands,) * 3, *(1,) * 6) for s, e in bounds)
        fields = {f.name: None for f in dataclasses.fields(fe.FusedRoutedE2M1MoE) if f.init}
        fields.update(gate=bundle, up=bundle, down=bundle, classes=classes, dispatch=None if len(classes) == 1 else
                      _make_dispatch_resources(torch.device("cpu"), fe._E2M1ClassKernel(False, I, H)))
        return fe.FusedRoutedE2M1MoE(**fields)
    ids = torch.tensor([[0, 3], [3, 1], [2, 2]], dtype=torch.int32)
    routing = rf._routing_tables(ids, torch.full(ids.shape, 0.5), E, torch.device("cpu"), (fe.BM,))
    out = torch.empty(0)
    for bounds, want in ((((0, E),), [False]), (((0, 1), (1, 3), (3, E)), [False, True, True])):
        seen.clear()
        owner(bounds)._launch(0, out, out, routing, a_row_mode=0, mul_weight=False, limit=float("inf"), out=out)
        assert [call[36] for call in seen] == want, bounds


def _bundle(blobs, part, tail=fe.TAIL_TUPLES, **cut):
    """The routed intake's stack; ``tail`` is the code rows its last tile is cut to."""
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    units = [_unit(b, tail=tail, **cut) for b in blobs]
    sizes = [(u.rep.words.numel(), u.rep.runs.shape[0]) for u in units]   # a mixed stack's own sizes
    axis = WindowUnitAxis(len(blobs), [part], family="e2m1", word_runs={part: sizes})
    for e, u in enumerate(units):
        axis.put(part, e, u)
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
def _stack(q256, cut=None, tail=fe.TAIL_TUPLES):
    """(gate, up, down bundles, per-expert float64 reference weights).  With
    ``cut`` it is a TP rank's shard: gate/up rows and down columns ``cut``
    (the down reference is then not built)."""
    gb, ub, db = _blobs(q256)
    if cut is None:
        return ((_bundle(gb, "gate_proj", tail), _bundle(ub, "up_proj", tail), _bundle(db, "down_proj", tail)),
                ([_ref_weight(b, None) for b in gb], [_ref_weight(b, None) for b in ub],
                 [_ref_weight(b, None) for b in db]))
    return ((_bundle(gb, "gate_proj", tail, rows=cut), _bundle(ub, "up_proj", tail, rows=cut),
             _bundle(db, "down_proj", tail, cols=cut)), None)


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


def _per_expert(w, a, expert_of_row):
    """float64 ``(a_r @ w_e(r).T, |a_r| @ |w_e(r)|.T)`` per row ``r``."""
    acc = torch.zeros(a.shape[0], w[0].shape[0], dtype=torch.float64, device="cuda")
    absacc = torch.zeros_like(acc)
    for e in range(len(w)):
        sel = (expert_of_row == e).nonzero().reshape(-1)
        acc[sel] = a[sel] @ w[e].T
        absacc[sel] = a[sel].abs() @ w[e].abs().T
    return acc, absacc


def _check(got, ref, bound, exact, what):
    """``exact``: the reference's one rounding sequence, bit for bit; else
    within one bf16 rounding plus the accumulation ``bound``."""
    from experiments.t4_code.fused_e2m1_check import compare

    result = compare(got, ref, bound, exact)
    assert result["ok"], f"{what}: {result}"


def _moe(q256, cut=None, gs13=1.0, gs2=1.0, tail=fe.TAIL_TUPLES):
    (gate, up, down), _ = _stack(q256, cut, tail)
    return fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=gs13, gs2=gs2)


@gpu
def test_captured_forwards_own_their_work_counters(monkeypatch):
    moe = _moe(512)
    ids, weights = _routing(51)
    x = _x(ids.size(0), H, "onehot", 52)
    expected = moe.gate_up(x, ids, weights)
    lib = fe._ext()
    launch = lib.routed_fused_forward_fp4
    counters = []

    def record(*args):
        counters.append(args[28])
        return launch(*args)

    monkeypatch.setattr(lib, "routed_fused_forward_fp4", record)
    graphs = []
    for _ in range(2):
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            output = moe.gate_up(x, ids, weights)
        graphs.append((graph, stream, output))
    assert counters[0].data_ptr() != counters[1].data_ptr(), "captured forwards share a work counter"
    assert "routed_fused.counters" not in dict(moe.named_tables())
    assert not hasattr(moe, "counters")
    for _ in range(2):
        for graph, stream, output in graphs:
            with torch.cuda.stream(stream):
                output.fill_(float("nan"))
                graph.replay()
        for _, stream, output in graphs:
            torch.cuda.current_stream().wait_stream(stream)
            assert torch.equal(output, expected)


@gpu
def test_dense_preparation_rejects_an_unordered_permutation():
    unit = _unit(_blobs(512)[2][0])
    bad = _replace(unit, rep=_replace(unit.rep, perm=unit.rep.perm.flip(0)))
    with pytest.raises(GrammarError, match="ascending column order"):
        fe.prepare_dense_role(bad, 1.0)


@gpu
def test_prepared_dense_global_owns_its_value():
    unit = _unit(_blobs(512)[2][0])
    scale = torch.tensor(2.0, device="cuda", requires_grad=True)
    role = fe.prepare_dense_role(unit, scale)
    with torch.no_grad():
        scale.fill_(4.0)
    assert role.gs.item() == 2.0, "the caller changed the prepared activation global"
    assert not role.gs.requires_grad and not role.ratio.requires_grad


@gpu
@pytest.mark.parametrize("owner", ["dense", "gate", "up", "down"])
@pytest.mark.parametrize("weight,activation", [(torch.finfo(torch.float32).max, 0.5),
                                               (torch.finfo(torch.float32).tiny, 2.0**24 * 2)])
def test_preparation_requires_a_finite_positive_fp32_ratio(owner, weight, activation):
    if owner == "dense":
        unit = _replace(_unit(_blobs(512)[2][0]), global_scale=weight)
        with pytest.raises(GrammarError, match="ratio"):
            fe.prepare_dense_role(unit, activation)
    else:
        bundles = dict(zip(("gate", "up", "down"), _stack(512)[0]))
        b = bundles[owner]
        bundles[owner] = _replace(b, global_all=torch.full_like(b.global_all, weight))
        with pytest.raises(GrammarError, match=owner + ".*ratio"):
            fe.FusedRoutedE2M1MoE.from_bundles(**bundles, gs13=activation, gs2=activation)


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


def _mode0(moe, x, ids, rw, limit=float("inf")):
    """The gate/up launch with the SwiGLU epilogue into route-sorted rows."""
    routing = moe._routing(ids, rw)
    xq, sfa = moe._quantized(x, moe.gs13)
    act = torch.empty((routing.routes, moe.down.cols), dtype=torch.bfloat16, device="cuda")
    moe._launch(0, xq, sfa, routing, a_row_mode=0, mul_weight=False, limit=limit, out=act)
    return act, routing


@gpu
@pytest.mark.parametrize("q256", Q256)
@pytest.mark.parametrize("cut", [None, (512, I)])
def test_a_cut_last_tile_serves_bitwise_as_the_whole_tile(q256, cut):
    """tessera#2694: the routed stack's last tile cut to whole 128-tuple items
    (gate/up 640 of 1024 tuples, down 256 of 512; a rank's gate/up rows 512..1280,
    384 tuples entered mid-stream, its down columns on a 256-column superblock)
    holds fewer words and serves every launch bit for bit
    as the whole-tile layout of the same wires: gate/up route-preserved (mode
    1) and with the SwiGLU epilogue (mode 0), and down (mode 2)."""
    ids, rw = _routing(q256 + 7)
    x = _x(ids.shape[0], H, "random", q256 + 7)
    cut_moe, whole = (_moe(q256, cut, gs13=_gs(x), tail=tail) for tail in (fe.TAIL_TUPLES, rf.TILE_ROWS))
    code_rows, tile, item = (cut[1] - cut[0] if cut else I) // 2, rf.TILE_ROWS, fe.TAIL_TUPLES
    (cut_c,), (whole_c,) = cut_moe.classes, whole.classes
    assert (cut_c.rows_p_gate_up, cut_c.rows_p_down) == (-(-code_rows // item) * item, H // 2)
    assert (whole_c.rows_p_gate_up, whole_c.rows_p_down) == (-(-code_rows // tile) * tile, tile)
    for name in ("gate", "up", "down"):
        rows_p = cut_c.rows_p_down if name == "down" else cut_c.rows_p_gate_up
        words = getattr(cut_c, name).words
        assert words.shape[1] == rows_p * int(getattr(cut_moe, name).tile_words[0]) // tile
        assert words.shape[1] < getattr(whole_c, name).words.shape[1]
    pairs = [(cut_moe.gate_up(x, ids, rw), whole.gate_up(x, ids, rw))]
    pairs.append((_mode0(cut_moe, x, ids, rw)[0], _mode0(whole, x, ids, rw)[0]))
    xa = _x(ids.numel(), cut_moe.down.cols, "random", q256 + 8)
    pairs.append((cut_moe.down_routes(xa, ids, rw), whole.down_routes(xa, ids, rw)))
    torch.cuda.synchronize()
    for mode, (got, want) in zip((1, 0, 2), pairs):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"mode {mode} q256={q256} cut={cut}"


@gpu
@pytest.mark.parametrize("q256", range(rf.RATE_MIN * 128, rf.RATE_MAX * 128 + 1, 64))
def test_each_e2m1_run_table_against_the_reader(q256):
    """Exercise every input column on both experts, then check dense input sums."""
    width = 256
    parts = ("gate_proj", "up_proj", "down_proj")
    blobs = [[_encode(width, width, q256, q256 * 10 + 2 * part + e) for e in range(2)]
             for part in range(len(parts))]
    bundles = [_bundle(pair, part) for pair, part in zip(blobs, parts)]
    weights = [[_ref_weight(blob, None) for blob in pair] for pair in blobs]
    gs = 2.0
    moe = fe.FusedRoutedE2M1MoE.from_bundles(*bundles, gs13=gs, gs2=gs)
    role = fe.prepare_dense_role(_unit(blobs[2][0]), gs)
    rate, remainder = divmod(q256, 128)
    (c,) = moe.classes
    for runs in (c.gate.runs, c.up.runs, c.down.runs, role.runs):
        assert runs[:, (0, 4)].tolist() == [[rate, rate + 1 if remainder else 0]] * len(runs)

    flat = torch.tensor([1, 0], device="cuda").repeat(width)
    ids = flat[:, None]
    rw = torch.ones_like(ids, dtype=torch.float32)
    dense_rows = flat == 0
    for kind in ("onehot", "random"):
        exact = kind == "onehot"
        x = (torch.eye(width, device="cuda", dtype=torch.bfloat16).repeat_interleave(2, dim=0)
             if exact else _x(len(flat), width, kind, q256))
        a = _a_deq(x, gs)
        gu = moe.gate_up(x, ids, rw).reshape(len(flat), 2 * width)
        gate, up = gu.chunk(2, dim=1)
        down = moe.down_routes(x, ids, rw)
        for bundle, w, got, part in zip(bundles, weights, (gate, up, down), parts):
            acc, absolute = _per_expert(w, a, flat)
            scale = (bundle.global_all / gs)[flat, None]
            ref = (acc.float() * scale).double() if exact else acc * scale
            bound = absolute * scale * width * 2.0 ** -23
            _check(got, ref, bound, exact, part)
            if part == "down_proj":
                for split in (1, 2):
                    dense = fe.dense_forward(role, x[dense_rows], k_split=split)
                    _check(dense, ref[dense_rows], bound[dense_rows], exact, f"dense split={split}")

        act, _ = _mode0(moe, x, ids, rw)
        g, u = gate.float(), up.float()
        sorted_rows = flat.argsort(stable=True)
        swiglu = ((g / (1.0 + torch.exp(-g))) * u)[sorted_rows].double()
        _check(act, swiglu, torch.zeros_like(swiglu), exact, "swiglu")



@gpu
def test_swiglu_preserves_nan_expert_scales():
    moe = _moe(512)
    moe.ratio_gate[0] = float("nan")
    moe.ratio_up[1] = float("nan")
    ids = torch.arange(E, dtype=torch.int32, device="cuda").view(-1, 1)
    x = _x(E, H, "onehot", 41)
    expected = (ids < 2).expand(-1, I)
    for limit in (0.5, float("inf")):
        out, _ = _mode0(moe, x, ids, torch.ones_like(ids, dtype=torch.float32), limit)
        assert torch.equal(out.isnan(), expected), "SwiGLU must preserve both NaN expert scales"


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
    decodes the whole block from the role's words, and every row it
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
@pytest.mark.parametrize("q256", Q256)
@pytest.mark.parametrize("rows, cut", [(32, None), (288, None), (512, None), (1280, None), (1280, (512, 1088))])
def test_a_cut_dense_role_serves_bitwise_as_the_whole_role(rows, cut, q256):
    """tessera#2696: a dense role whose last tile is cut to whole 128-tuple
    items (a rank's rows 512..1088 entered mid-stream from a carried state)
    holds fewer words and serves T1 and T2, unsplit and at the cap, bit for
    bit as the whole-tile role of the same wire."""
    blob = _encode(rows, H, q256, 9100 + rows + q256)
    extent = {} if cut is None else {"rows": cut}
    held = (rows if cut is None else cut[1] - cut[0]) // 2
    x = _x(100, H, "random", rows + q256)
    gs = _gs(x)
    units = [_unit(blob, tail=tail, **extent) for tail in (fe.TAIL_TUPLES, rf.TILE_ROWS)]
    for unit, tail in zip(units, (fe.TAIL_TUPLES, rf.TILE_ROWS)):
        assert unit.rep.rows_p == -(-held // tail) * tail
    t1 = [fe.prepare_dense_role(unit, gs) for unit in units]
    t2 = [fe.prepare_dense_role_t2(unit) for unit in units]
    assert t1[0].words.numel() * rf.TILE_ROWS == units[0].rep.rows_p * t1[0].tile_words
    assert [int(role.has_init[0]) for role in t1] == [int(cut is not None)] * 2
    for k_split in (1, fe.dense_split_max(H)):
        pairs = [[fe.dense_forward(role, x, k_split=k_split) for role in t1],
                 [fe.dense_forward_t2(role, x, k_split=k_split) for role in t2]]
        torch.cuda.synchronize()
        for name, (got, want) in zip(("T1", "T2"), pairs):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (name, rows, cut, q256, k_split)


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


def _raw_window(library, *, routed, m=4, split=1, k=256):
    """One rate-4, all-zero projection with a valid prefix for each native ABI."""
    fp4 = library == "e2m1"
    lib = fe._ext() if fp4 else rf._ext(library)
    fp8 = lib.FAMILY_FP8
    n, e = 1280 if routed else 256, 2 if routed else 1
    tile_words = 16 * k * 4
    tile_rows = 1024 if fp4 else 512
    with torch.device("cuda"):
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype)

        x = zeros((m, k // 2 if fp4 else k),
                  torch.uint8 if fp4 else torch.float8_e4m3fn if fp8 else torch.bfloat16)
        args = {"mode": 0} if routed else {}
        if not fp4:
            args["fp8"] = fp8
        args["x"] = x
        args["a_scale"] = zeros((m, k // 16), torch.uint8) if fp4 else zeros(m, torch.float32)
        projection = dict(words=zeros((e, ((n + tile_rows - 1) // tile_rows) * tile_words)),
                          table=zeros((e, rf.TABLE_ENTRIES), torch.uint8 if fp4 or lib.FAMILY_MMA8 else torch.int16),
                          init=zeros((e, k)), has_init=zeros(e))
        if fp4:
            projection.update(plane=zeros((e, n * k // 32), torch.uint8), lut=zeros((e, 16), torch.uint8),
                              ratio=torch.ones(e))
        else:
            projection["wscale"] = torch.ones((e, n))
        projection["runs"] = torch.tensor([[4, 0, k, 0, 0, k, 0, tile_words]], dtype=torch.int32).repeat(e, 1)
        projection["desc"] = zeros((e, k // lib.BK, fe.DESC_WORDS if fp4 else rf.BDESC_INTS))
        for field, tensor in projection.items():
            for suffix in (("0", "1") if routed else ("",)):
                args[field + suffix] = tensor
        if fp4:
            args["N"] = n
        args.update(tile_words=tile_words, slot_words=8)
        if fp4 and routed:
            args["rows_p"] = -(-n // tile_rows) * tile_rows // 2
        if routed:
            if not fp4:
                args["piece_major"] = False
            args.update(offsets=torch.tensor([0, m // 2, m], dtype=torch.int32),
                        flat_sorted=torch.arange(m, dtype=torch.int32), rw_sorted=torch.ones(m),
                        item_off=torch.tensor([0, 1, 2], dtype=torch.int32))
        args["counter"] = zeros(1)
        if routed:
            args.update(top_k=1, a_row_mode=0, mul_weight=False, limit=1.0)
        else:
            args.update(k_split=split, partial=zeros((split, m, n) if split > 1 else 0, torch.float32))
        args.update(out=torch.full((m, n), float("nan"), dtype=torch.bfloat16), grid=1)
        if fp4 and routed:
            args["pdl"] = False
        if not fp4:
            args["bm"] = rf.BM
    name = ("routed_fused_forward" if routed else "dense_forward") + ("_fp4" if fp4 else "")
    return getattr(lib, name), args


def _offset_tensor(tensor, elements):
    return tensor.new_empty(tensor.numel() + elements)[elements:].view_as(tensor)


def _check_raw_refusal(op, args, message):
    # Record launches without replay. Invalid buffer arguments never reach a running kernel.
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        with pytest.raises(RuntimeError, match=message):
            op(*args.values())


@gpu
@pytest.mark.parametrize("library", [*rf.LIBRARIES, "e2m1"])
@pytest.mark.parametrize("routed", [True, False], ids=["routed", "dense"])
@pytest.mark.parametrize("field", ["small_slot", "large_slot", "device", "out_offset", "out_alias", "runs", "claims"])
def test_raw_window_launch_contract(library, routed, field):
    op, args = _raw_window(library, routed=routed)
    op(*args.values())
    assert torch.all(args["out"] == 0)
    args["counter"].zero_()
    if field.endswith("slot"):
        args["slot_words"] = 4 if field == "small_slot" else 16
        message = "slot_words"
    elif field == "device":
        key = "init1" if routed else "init"
        args[key] = args[key].cpu()
        message = "init.*device"
    elif field == "out_offset":
        args["out"] = _offset_tensor(args["out"], 1)
        message = "out.*4-byte"
    elif field == "out_alias":
        x, out = args["x"], args["out"]
        args["x"] = out.view(x.dtype).flatten()[:x.numel()].view_as(x)
        message = "out.*overlap"
    elif field == "runs":
        key = "runs1" if routed else "runs"
        args[key] = _offset_tensor(args[key], 1).copy_(args[key])
        message = "runs.*16-byte"
    else:
        args["grid"] = torch.iinfo(torch.int32).max
        message = "work items"
    _check_raw_refusal(op, args, message)


@gpu
@pytest.mark.parametrize("routed,field", [(True, "x"), (True, "rw_sorted"),
                                          (False, "wscale"), (False, "partial"), (False, "out")])
def test_raw_window_refuses_negative_view(routed, field):
    op, args = _raw_window("value", routed=routed, split=2)
    args[field] = torch._neg_view(args[field])
    _check_raw_refusal(op, args, field + ".*negative view")


@gpu
def test_dense_output_allows_a_row_gap_and_refuses_an_overlapping_second_row():
    op, args = _raw_window("value", routed=False)
    m, n = args["out"].shape
    backing = args["out"].new_full((m, 3 * n), float("nan"))
    args["out"] = backing[:, :n]
    args["wscale"] = backing[0, n:].view(torch.float32).reshape(1, n).fill_(1)
    op(*args.values())
    assert torch.all(args["out"] == 0)
    assert torch.all(args["wscale"] == 1)
    args["counter"].zero_()
    args["wscale"] = backing[1, :2 * n].view(torch.float32).reshape(1, n)
    _check_raw_refusal(op, args, "out.*overlap.*wscale")


@gpu
@pytest.mark.parametrize("library", [*rf.LIBRARIES, "e2m1"])
@pytest.mark.parametrize("field", ["words", "has_init", "a_row_mode", "top_k", "token_rows", "sorted_rows", "flat_rows"])
def test_raw_routed_metadata(library, field):
    op, args = _raw_window(library, routed=True)
    if field == "words":
        w = args["words0"]
        args["words0"] = args["words1"] = w.new_empty((w.size(0), w.size(1) - 4))
    elif field == "has_init":
        args["has_init1"] = args["has_init1"].repeat_interleave(2)[::2]
    elif field in ("a_row_mode", "top_k"):
        args[field] = 3 if field == "a_row_mode" else 0
    else:
        args["a_row_mode"] = ("token_rows", "sorted_rows", "flat_rows").index(field)
        args["top_k"] = 2
    if field in ("sorted_rows", "flat_rows"):
        args["x"], args["a_scale"] = args["x"][:2], args["a_scale"][:2]
    _check_raw_refusal(op, args, "x rows" if field.endswith("rows") else field)


@gpu
@pytest.mark.parametrize("library", list(rf.LIBRARIES))
@pytest.mark.parametrize("routed", [True, False], ids=["routed", "dense"])
def test_raw_activation_requires_vector_alignment(library, routed):
    op, args = _raw_window(library, routed=routed)
    args["x"] = _offset_tensor(args["x"], 1)
    _check_raw_refusal(op, args, "x.*16-byte")


@gpu
@pytest.mark.parametrize("library", [*rf.LIBRARIES, "e2m1"])
@pytest.mark.parametrize("field", ["out", "partial"])
def test_raw_split_reduce_requires_vector_alignment(library, field):
    op, args = _raw_window(library, routed=False, split=2)
    args[field] = _offset_tensor(args[field], 2 if field == "out" else 1)
    _check_raw_refusal(op, args, field + ".*" + ("8-byte" if field == "out" else "16-byte"))


@gpu
@pytest.mark.parametrize("library", [*rf.LIBRARIES, "e2m1"])
@pytest.mark.parametrize("routed", [True, False], ids=["routed", "dense"])
def test_raw_last_int32_claim_is_reserved_for_the_grid(library, routed):
    lib = fe._ext() if library == "e2m1" else rf._ext(library)
    if routed:
        # Each expert has one route and one superblock.
        op, args = _raw_window(library, routed=True, m=2)
        half = fe.HALF_ROWS if library == "e2m1" else rf.HALF
        items = 2 * (args["out"].size(1) // half)
    else:
        op, args = _raw_window(library, routed=False, m=rf.BM + 1, split=2)
        items = 2 * 2 * (args["out"].size(1) // lib.BN)
    args["grid"] = torch.iinfo(torch.int32).max - items
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        op(*args.values())
    args["grid"] += 1
    _check_raw_refusal(op, args, "work items")


@gpu
@pytest.mark.parametrize("library", [*rf.LIBRARIES, "e2m1"])
def test_raw_empty_dense_split_counts_terminal_claims(library):
    op, args = _raw_window(library, routed=False, split=2, m=0)
    op(*args.values())
    assert args["counter"].item() == args["grid"]
    args["grid"] = 0
    with pytest.raises(RuntimeError, match="grid"):
        op(*args.values())


@gpu
@pytest.mark.parametrize("field", ["routed", "out", "overlap"])
def test_raw_token_sum_checks_vector_storage(field):
    op = rf._ext("value").token_sum
    routed = torch.ones((4, 8), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(routed[:2])
    op(routed, out, 2)
    assert torch.all(out == 2)
    if field == "overlap":
        out = routed[:2]
    elif field == "routed":
        routed = _offset_tensor(routed, 1)
    else:
        out = _offset_tensor(out, 1)
    _check_raw_refusal(op, dict(routed=routed, out=out, top_k=2),
                       "out.*overlap" if field == "overlap" else field + ".*16-byte")


def test_shared_memory_opt_in_follows_the_device(tmp_path):
    """Run both production launchers with two modeled CUDA devices."""
    import os
    import re
    import shutil
    import subprocess

    source = (Path(fe.__file__).parent / "serving/csrc/routed_fused_window.cu").read_text()
    start = source.index("\n}", source.index("int max_dynamic_smem_bytes(")) + 2
    ceil_start = source.index("constexpr int64_t ceil_blocks(")
    ceil_blocks = source[ceil_start:source.index("\n}", ceil_start) + 2]
    variant = source[start:source.index("\n}", source.index("void launch_variant(", start)) + 2]
    start = source.index("template <int MODE, bool DENSE, bool SPLIT, int RL, bool TWO>\nvoid launch_pair(")
    pair = source[start:source.index("\n}", start) + 2]
    launchers = re.sub(r"^    .*<<<.*>>>\(p\);", "", variant + "\n" + pair, flags=re.MULTILINE)
    program = r"""
#include <cstdio>
#include <mutex>
#include <vector>
int device = 0, calls[2] = {};
namespace c10::cuda { int current_device() { return device; } int device_count() { return 2; } }
using cudaStream_t = int;
struct Params { int slot_words, rows_x, dense_sb_group, gate_up_shared, scale_shift; };
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 0;
template <auto...> void routed_fused_kernel() {}
template <auto...> void routed_fused_fp4_kernel() {}
int cudaFuncSetAttribute(void(*)(), int, int) { ++calls[device]; return 0; }
#define C10_CUDA_CHECK(call) (void)(call)
#define C10_CUDA_KERNEL_LAUNCH_CHECK()
int launch_smem_bytes(int, int, int, bool, bool = false) { return 65536; }
int smem_bytes(int, int, bool = false) { return 65536; }
// The programmatic dependent launch path (tessera#2734).
constexpr int THREADS = 384;
struct dim3 { dim3(int = 1) {} };
enum { cudaLaunchAttributeProgrammaticStreamSerialization = 1 };
struct cudaLaunchAttribute { int id; struct { int programmaticStreamSerializationAllowed; } val; };
struct cudaLaunchConfig_t { dim3 gridDim, blockDim; int dynamicSmemBytes; cudaStream_t stream;
                            cudaLaunchAttribute* attrs; int numAttrs; };
template <class... A> int cudaLaunchKernelEx(const cudaLaunchConfig_t*, void(*)(), A&&...) { return 0; }
""" + ceil_blocks + "\n" + launchers + r"""
int main() {
    for (int d : {0, 1, 0, 1}) {
        device = d;
        launch_variant<false,0,false,false,4,false,64,false>({8}, 1, 0);
        for (int shift : {0, 1, 4}) {
            launch_pair<0,false,false,4,false>({8, 0, 0, 0, shift}, 1, 0);
            launch_pair<0,false,false,4,false>({8, 0, 0, 0, shift}, 1, 0, false, true);
        }
        for (int group : {2, 1})
            launch_variant<false,2,true,false,4,false,64,false>({8, 128, group}, 1, 0);
    }
    std::printf("%d %d", calls[0], calls[1]);
}
"""
    binary = tmp_path / "opt-in"
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler, "the shared-memory opt-in test requires a C++ compiler"
    subprocess.run([compiler, "-std=c++17", "-pthread", "-x", "c++", "-", "-o", str(binary)],
                   input=program, text=True, check=True)
    calls = subprocess.check_output([str(binary)], text=True)
    assert calls == "5 5", f"expected all five kernels to opt in once on each device, got {calls}"


# ----------------------------------------------------------------------------- held code tables (tessera#2560)

@gpu
@pytest.mark.parametrize("layout,rows", [("shared", (1, 1, 1)), ("per_expert_up", (1, E, 1)),
                                         ("gate_up", (E, E, E)), ("natural", None)])
def test_held_code_tables_serve_the_bits_of_distinct_tables(layout, rows, monkeypatch):
    """The held code tables (one ``[1, 2^L]`` row, gate and up one tensor)
    give the bits of the same tables passed as three distinct ``[E, 2^L]``
    copies, in all three modes (the forward is modes 0 and 2, ``gate_up`` is
    mode 1), compared as int16 so a signed zero counts.  The held owner
    launches first, so a shared launch opts its specialization in before the
    distinct one (8e08af566)."""
    (gate, up, down), _ = _stack(512)
    if layout != "natural":
        row = gate.codes_all[0]
        shifts = {"shared": ((0,) * E,) * 3, "per_expert_up": ((0,) * E, tuple(range(E)), (0,) * E),
                  "gate_up": (tuple(range(E)), tuple(range(E)), tuple(range(7, 7 + E)))}[layout]
        gate, up, down = (_replace(b, codes_all=torch.stack([torch.roll(row, k) for k in s]).contiguous())
                          for b, s in zip((gate, up, down), shifts))
    held = fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=1.0, gs2=1.0)
    if rows is not None:
        assert tuple(int(b.codes_all.shape[0]) for b in (held.gate, held.up, held.down)) == rows
    ids, rw = _routing(61)
    x = _x(ids.size(0), H, "random", 62)
    first = (held(x, ids, rw), held.gate_up(x, ids, rw))
    monkeypatch.setattr(fe, "shared_tables", lambda tables, experts: tuple(t.expand(experts, -1).clone() for t in tables))
    distinct = fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=1.0, gs2=1.0)
    assert all(b.codes_all.shape[0] == E for b in (distinct.gate, distinct.up, distinct.down))
    for got, want in zip(first, (distinct(x, ids, rw), distinct.gate_up(x, ids, rw))):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@gpu
def test_codes_aliased_with_another_shape_are_refused():
    """The host reads gate/up sharing from tensor identity; one storage seen
    at two shapes is refused by name rather than read as shared."""
    held = _moe(512)
    whole = held.gate.codes_all.expand(E, -1).contiguous()
    (c,) = held.classes          # a launch reads its class's operands
    bad = _replace(held, classes=(_replace(c, gate=_replace(c.gate, codes=whole), up=_replace(c.up, codes=whole[:1])),))
    ids, rw = _routing(63)
    with pytest.raises(RuntimeError, match="codes1 shares codes0's storage with another shape"):
        bad.gate_up(_x(ids.size(0), H, "random", 64), ids, rw)


# ------------------------------------------------------------- expert classes (tessera#2726)
#: Two storage classes: experts 0-1 at a two-run rate, 2-3 at rate 8 (the largest slot).
CLASS_RUNGS = (448, 448, 1024, 1024)


def _class_moe(rungs, two_term, lazy=False):
    """The stack whose expert ``e`` is ``_blobs(rungs[e])``'s expert ``e``, as storage classes.
    ``lazy``: each weight global is a lazily negated view over negative storage."""
    import dataclasses

    blobs = [[_blobs(rungs[e])[p][e] for e in range(E)] for p in range(3)]
    gate, up, down = (_bundle(b, part) for b, part in zip(blobs, ("gate_proj", "up_proj", "down_proj")))
    if lazy:
        gate, up, down = (dataclasses.replace(b, global_all=(-b.global_all)._neg_view()) for b in (gate, up, down))
    scales = {} if two_term else {"gs13": 2.0, "gs2": 2.0}
    return fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, expert_classes=_descriptors(rungs),
                                              two_term_act=two_term, **scales)


def _descriptors(rungs):
    """The contiguous storage classes of per-expert ``rungs``."""
    classes = []
    for e, q in enumerate(rungs):
        if classes and classes[-1]["q256"]["w2"] == [q]:
            classes[-1]["end"] = e + 1
        else:
            classes.append({"start": e, "end": e + 1, "q256": {"w13": [q, q], "w2": [q]}})
    return classes


def _class_routing(tokens, seed, classes, forced=None):
    """Each token routes to both experts of one class (``forced``, else drawn), so its output
    reads one class only."""
    g = torch.Generator().manual_seed(seed)
    which = (torch.randint(0, len(classes), (tokens,), generator=g) if forced is None
             else torch.full((tokens,), forced))
    ids = torch.stack([torch.tensor(classes[int(c)])[torch.randperm(2, generator=g)] for c in which])
    rw = (torch.rand(ids.shape, generator=g) + 0.25).float()
    return ids.cuda(), rw.cuda(), which.cuda()


@gpu
@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
@pytest.mark.parametrize("tokens", [1, 512])
def test_each_class_serves_bitwise_as_its_own_rate_stack(two_term, tokens):
    """A two-class stack serves a class's tokens bit for bit as the one-class stack of that
    class's rate holding the same experts: the forward, gate/up and down."""
    mixed = _class_moe(CLASS_RUNGS, two_term)
    assert [(c.start, c.end) for c in mixed.classes] == [(0, 2), (2, 4)]
    assert mixed.classes[0].tile_words_gate_up != mixed.classes[1].tile_words_gate_up
    ones = [_class_moe((q,) * E, two_term) for q in (448, 1024)]
    assert all(len(one.classes) == 1 and one.dispatch is None for one in ones)
    x = _x(tokens, H, "random", tokens + 4)
    xa = _x(tokens * TOP_K, I, "random", tokens + 5)
    # One token is routed into each class in turn; 512 tokens draw their class.
    for forced in (range(len(ones)) if tokens == 1 else (None,)):
        ids, rw, which = _class_routing(tokens, tokens + 3, ((0, 1), (2, 3)), forced)
        for c, one in enumerate(ones):
            rows = which == c
            if not bool(rows.any()):
                continue
            for what, run in (("forward", lambda m: m(x, ids, rw)), ("gate_up", lambda m: m.gate_up(x, ids, rw)),
                              ("down", lambda m: m.down_routes(xa, ids, rw))):
                got, want = run(mixed)[rows], run(one)[rows]
                assert got.shape[0] and torch.equal(got.view(torch.int16), want.view(torch.int16)), \
                    f"{what} class {c} T={tokens}"


@gpu
@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_a_class_owner_rebuilds_from_its_own_shared_table_bundles(two_term):
    """The owner's bundles hold one ``[1, 2^14]`` code table every expert reads; a class
    owner rebuilt from them admits each class past expert 0 and serves the same bits."""
    import dataclasses

    mixed = _class_moe(CLASS_RUNGS, two_term)
    row = mixed.gate.codes_all[:1].clone()
    gate, up, down = (dataclasses.replace(b, codes_all=row) for b in (mixed.gate, mixed.up, mixed.down))
    first = fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, expert_classes=_descriptors(CLASS_RUNGS),
                                               two_term_act=two_term, **({} if two_term else {"gs13": 2.0, "gs2": 2.0}))
    assert tuple(first.gate.codes_all.shape) == (1, rf.TABLE_ENTRIES)
    again = fe.FusedRoutedE2M1MoE.from_bundles(first.gate, first.up, first.down,
                                               expert_classes=_descriptors(CLASS_RUNGS), two_term_act=two_term,
                                               **({} if two_term else {"gs13": 2.0, "gs2": 2.0}))
    ids = torch.randint(0, E, (64, TOP_K), generator=torch.Generator().manual_seed(71)).cuda()
    rw = torch.rand(64, TOP_K, generator=torch.Generator().manual_seed(72)).float().cuda() + 0.25
    x = _x(64, H, "random", 73)
    assert torch.equal(again(x, ids, rw).view(torch.int16), first(x, ids, rw).view(torch.int16))


def _split(moe, bounds):
    """``moe``'s one class split at ``bounds`` into classes of the same rate."""
    import dataclasses
    from tessera.routed_class_dispatch import _make_dispatch_resources

    (c,) = moe.classes

    def part(ops, s, e):
        return fe._E2M1Operands(*(t if f.name == "codes" and t.shape[0] == 1 else t[s:e]
                                  for f, t in ((f, getattr(ops, f.name)) for f in dataclasses.fields(ops))))

    classes = tuple(dataclasses.replace(c, start=s, end=e, gate=part(c.gate, s, e), up=part(c.up, s, e),
                                        down=part(c.down, s, e)) for s, e in bounds)
    kernel = fe._E2M1ClassKernel(moe.two_term_act, int(moe.gate.rows), int(moe.down.rows))
    return dataclasses.replace(moe, classes=classes, dispatch=_make_dispatch_resources(moe.device, kernel))


@gpu
@pytest.mark.parametrize("tokens", [1, 512])
def test_lazily_negated_weight_globals_serve_the_bits_of_plain_ones(tokens):
    """A two-term class stack whose weight globals are lazy negative views over negative
    storage serves the bits of the same stack with plain globals, eager and under a graph:
    the views are resolved before the class chain, never inside it (tessera#2734)."""
    plain, lazy = (_class_moe(CLASS_RUNGS, True, lazy=flag) for flag in (False, True))
    g = torch.Generator().manual_seed(tokens + 21)
    ids = torch.randint(0, E, (tokens, TOP_K), generator=g).cuda()
    rw = torch.rand(tokens, TOP_K, generator=g).float().cuda() + 0.25
    x = _x(tokens, H, "random", tokens + 22)
    want = plain(x, ids, rw)
    assert torch.equal(lazy(x, ids, rw).view(torch.int16), want.view(torch.int16))
    lazy(x, ids, rw)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        captured = lazy(x, ids, rw)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), want.view(torch.int16))


@gpu
@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_class_dispatch_is_bitwise_the_one_launch_and_replays_under_a_graph(two_term):
    """Classes of one rate launch through the class dispatcher bit for bit as the one direct
    launch (sliced offsets and prefix, device-set counters, the fixed-order token sum), and a
    captured graph replays new routes bit for bit as eager, for one rate and for two."""
    one = _class_moe((448,) * E, two_term)
    split = _split(one, ((0, 1), (1, 3), (3, 4)))
    mixed = _class_moe(CLASS_RUNGS, two_term)
    for tokens in (1, 512):
        ids = torch.randint(0, E, (tokens, TOP_K), generator=torch.Generator().manual_seed(tokens)).cuda()
        rw = torch.rand(tokens, TOP_K, generator=torch.Generator().manual_seed(tokens + 1)).float().cuda() + 0.25
        x = _x(tokens, H, "random", tokens + 12)
        want = one(x, ids, rw)
        assert torch.equal(split(x, ids, rw).view(torch.int16), want.view(torch.int16)), f"split T={tokens}"
        for moe in (split, mixed):
            static = (x.clone(), ids.clone(), rw.clone())
            moe(*static)
            graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(graph, stream=stream):
                captured = moe(*static)
            torch.cuda.current_stream().wait_stream(stream)
            for seed in (1, 2):
                g = torch.Generator().manual_seed(100 * seed + tokens)
                static[0].copy_(_x(tokens, H, "random", 100 * seed + tokens))
                static[1].copy_(torch.randint(0, E, (tokens, TOP_K), generator=g).cuda())
                static[2].copy_(torch.rand(tokens, TOP_K, generator=g).float().cuda() + 0.25)
                graph.replay()
                eager = moe(*static)
                torch.cuda.synchronize()
                assert torch.equal(captured.view(torch.int16), eager.view(torch.int16)), f"replay T={tokens}"


def test_e2m1_builds_for_the_activation_device(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from torch.utils import cpp_extension

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
    monkeypatch.delenv("TESSERA_PLATFORM_TOKEN", raising=False)
    monkeypatch.delenv(fe.PREFETCH_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, device))
    monkeypatch.setattr(fe, "_load", fe.device_cache(fe._load.__wrapped__))
    monkeypatch.setattr(fe, "_LIB", None)
    monkeypatch.setattr(fe, "_LIB_PREFETCH", None)
    builds = []

    def compile(**kwargs):
        flags = kwargs["extra_cuda_cflags"]
        builds.append(flags)
        return SimpleNamespace(**dict(fe.library_abi(0), SHARED_TABLE_LAYOUT=rf.SHARED_TABLE_LAYOUT),
                               quantize_t2=lambda x: flags)

    monkeypatch.setattr(cpp_extension, "load", compile)
    for index in (1, 0, 1):
        flags = fe.quantize_t2(SimpleNamespace(device=torch.device("cuda", index)))
        assert f"arch=compute_12{index}a,code=sm_12{index}a" in flags
    assert len(builds) == 2


def _call_args(text, name):
    """The balanced argument text of each ``name(`` call in ``text``."""
    found, start = [], 0
    while (start := text.find(name + "(", start)) >= 0:
        end, depth = start + len(name), 0
        while True:
            depth += (text[end] == "(") - (text[end] == ")")
            end += 1
            if not depth:
                break
        found.append(text[start + len(name) + 1:end - 1])
        start = end
    return found


def test_t2_quantizer_is_the_shared_single_pass_launch():
    """tessera#3092: the E2M1 T2 quantizer is one launch of the shared register-resident quantizer.

    The E2M1 library builds without ``--fmad=false``, so no product in the shared header may feed a
    division or a subtraction except through an explicit round-to-nearest intrinsic."""
    csrc = Path(fe.__file__).parent / "serving/csrc"
    fused = (csrc / "routed_fused_window.cu").read_text()
    assert "quantize_term" not in fused and "residual" not in fused[fused.index("namespace fp4"):]
    body = fused[fused.index("quantize_t2(torch::Tensor x) {"):]
    body = body[:body.index("\n}\n")]
    assert "<<<" not in body and "k % BK == 0" in body and "resolve_neg().contiguous()" in body
    assert "if (m)" in body and "launch_quantize<false>(" in body and ", 2, x.get_device()," in body
    header = (csrc / "nvfp4_quant.cuh").read_text()
    for owner in (fused, (csrc / "multi_term_nvfp4.cu").read_text()):
        assert owner.count('#include "nvfp4_quant.cuh"') == 1
        assert "__global__ void quantize_" not in owner
    divisions = _call_args(header, "__fdiv_rn")
    for arg in divisions:
        for product in _call_args(arg, "__fmul_rn"):
            arg = arg.replace(f"__fmul_rn({product})", "")
        assert " * " not in arg, arg
    assert divisions
    assert "-=" not in header and "- decode(" not in header and "6.f) *" not in header
    # A width past opt-in shared memory takes the zero-shared-memory arm, never a refusal, and the
    # header is C++17: PyTorch builds both libraries with -std=c++17.
    assert "residual capacity" not in header and "[&]<" not in header and "operator()<" not in header
    assert "quantize_row<SwiGLU, false><<<rows, THREADS, 0, stream>>>(" in header


@gpu
@pytest.mark.parametrize("k", [32768, 65536])
def test_window_t2_wide_row_bits(k):
    # 2688 = 6 * 448. The first term rounds its neighbor 1 to zero.
    # The second term recovers that 1 with a multiplier of 2688.
    x = torch.zeros(3, k, dtype=torch.bfloat16, device="cuda")
    x[0, :2] = x[1, -2:] = x.new_tensor([2688, 1])
    q, sf, a = fe.quantize_t2(x)
    codes = x.new_zeros((2, 3, k // 2), dtype=torch.uint8)
    scales = x.new_zeros((2, 3, k // 16), dtype=torch.uint8)
    codes[:, 0, 0] = codes[:, 1, -1] = codes.new_tensor([0x07, 0x70])
    scales[:, 0, 0] = scales[:, 1, -1] = 0x7e
    assert torch.equal(q, codes) and torch.equal(sf, scales)
    assert torch.equal(a, a.new_tensor([[1, 1, 1], [2688, 2688, 1]]))


@gpu
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("shift", range(5))
def test_live_native_scale_planes(shift, routed):
    """Check both activation contracts against single products in every K16 slot."""
    k, m = 512, 32
    split = 1 if routed else 3  # kc0 in {0, 2, 5}: crosses K256 boundary on an odd chunk
    op, a = _raw_window("e2m1", routed=routed, k=k, m=m, split=split)
    n = a["N"] if routed else 160
    a["N"] = n
    if not routed:
        a["partial"] = a["partial"].new_empty(split * m * n)
    device = a["x"].device
    j = torch.arange(m, device=device)
    a["x"][j, 8 * j] = 2  # 1.0 at the first column of each K16 group
    a["a_scale"][:] = 48 + j
    lut = (48 + j[:16]).byte()
    rows = torch.arange(n, device=device)
    idx = (rows + torch.arange(m >> shift, device=device)[:, None]) % 16
    plane = ((idx[:, ::2] << 4) | idx[:, 1::2]).byte().flatten()
    for suffix in (("0", "1") if routed else ("",)):
        a["table" + suffix].fill_(0x22)
        a["lut" + suffix][:] = lut
        a["plane" + suffix] = plane.repeat(2 if routed else 1, 1)
    scales = lut.view(torch.float8_e4m3fn).float()
    weight = scales[(rows + (j[:, None] >> shift)) % 16]
    want = weight * (48 + j).byte().view(torch.float8_e4m3fn).float()[:, None]
    modes = ((2, want), (1, want.repeat(1, 2)[:, None, :])) if routed else ((None, want),)
    for mode, expected in modes:
        if mode is not None:
            a["mode"] = mode
        a["counter"].zero_()
        a["out"] = torch.empty_like(expected, dtype=torch.bfloat16)
        op(*a.values(), scale_shift=shift)
        assert torch.equal(a["out"], expected.bfloat16())
        a["counter"].zero_()
        a["out"].fill_(float("nan"))
        t2 = dict(a, x=a["x"].repeat(2, 1, 1), a_scale=a["a_scale"].repeat(2, 1, 1))
        if not routed:
            t2["partial"] = a["partial"].new_empty(split * m * n * 2)
        launch = fe._ext().routed_fused_forward_fp4_t2 if routed else fe._ext().dense_forward_fp4_t2
        launch(*t2.values(), torch.ones(2, m, device=device), None, shift)
        assert torch.equal(a["out"], (expected * 2).bfloat16())
    key = "plane1" if routed else "plane"
    for delta in (-16, 16):
        bad = a[key].new_empty((a[key].size(0), plane.numel() + delta))
        with pytest.raises(RuntimeError, match="plane"):
            op(*dict(a, **{key: bad}).values(), shift)
    for bad in (-1, 5):
        with pytest.raises(RuntimeError, match="scale_shift"):
            op(*a.values(), bad)
    if shift >= 3:
        _, unaligned = _raw_window("e2m1", routed=routed, k=320)
        with pytest.raises(RuntimeError, match="scale_group_k"):
            op(*unaligned.values(), shift)
    if not routed:
        def gather(p, s=shift, tokens=m):
            fe._ext().dense_gather_fp4(j[:tokens], out[:tokens], a["words"], a["table"], a["init"], a["has_init"],
                                      p, a["lut"], a["ratio"], a["runs"], a["desc"], n, a["tile_words"], s)
        out = torch.empty(m, k, device=device, dtype=torch.bfloat16)
        gather(a[key])
        assert torch.equal(out, weight[:, :m].T.repeat_interleave(16, 1).bfloat16())
        for delta in (-16, 16):
            with pytest.raises(RuntimeError, match="plane"):
                gather(a[key].new_empty((1, plane.numel() + delta)), tokens=0)
        for bad in (-1, 5):
            with pytest.raises(RuntimeError, match="scale_shift"):
                gather(a[key], bad, tokens=0)
