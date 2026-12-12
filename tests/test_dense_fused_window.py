"""The fused window kernel's DENSE identity (``tessera.routed_fused.dense_forward``;
contract v43, the dense follow-up to tessera#640).

A dense Linear is the E = 1, top-1, unweighted case of the routed lane, so the
same kernel serves it with identity routing and, for small M, a split over K
into an fp32 partial workspace that a fixed-order reduce sums before the one
bf16 rounding.  What this pins, against the same per-role definition oracle
the grouped and fused routed tests use (``window_gemm_grouped_support.Expert``)
and against the Triton window GEMM the module keeps as its other lane:

* parity for both window families at M = 1, 3, 64, 65, 200 and 1536, and at
  the first M the split model runs in one pass, so both the split-K regime
  (S > 1) and the one-pass regime (S = 1) are measured;
* a TP row cut's start state (``has_init``);
* the real GLM dense role shapes (down 4096x6144, gate/up 12288x4096 and
  their TP2 halves 4096x3072 and 6144x4096) at M = 1, 3, 64, 512 and 2048,
  held per element to a derived bound against the fp64 reference of the same
  quantised inputs and against the Triton lane;
* two-run bitwise equality (no atomics) and CUDA-graph replay against eager;
* the served module: ``prepare_dense_native_module`` decides the fused lane,
  stamps ``tessera::fused_window_dense`` under the family's decoder, serves a
  two-role module into column slices of one output, counts its 16-bit tables
  in the residency accounting, and keeps the Triton lane -- naming the reason
  -- under ``TESSERA_DENSE_FUSED=0`` or for a role the predicate refuses;
* the predicate's refusals by name, and the split-K model's two regimes.

The lane is a CUDA kernel JIT-built on first use; every GPU case here runs
as a Flux GPU job inside the pinned serving image (Flux GPU path rendered, not qualified)
(``experiments/routed_fused_tests.sh``).
"""

import dataclasses
import types
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera import routed_fused as rf                    # noqa: E402
from tessera.errors import GrammarError                   # noqa: E402
from tessera.grammar import bresenham_rate_schedule       # noqa: E402

import fused_bound as fb                                  # noqa: E402
from window_gemm_grouped_support import _quant  # noqa: E402

from dense_fused_window_support import (
    _a64, _bound, _module, _role, _scheme, _tessera, _within, COLS, ROWS,
)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the lane is a CUDA kernel")

#: The three libraries every kernel test runs on (see
#: ``test_routed_fused_window.LIBRARY_IDS``): the value family and the E4M3
#: family on each tensor-core instruction.
LIBRARY_IDS = ["value", "e4m3", "e4m3mma"]


@pytest.fixture
def family(request, monkeypatch):
    lib = request.param
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3" if lib == "e4m3mma" else "f16")
    return "e4m3" if lib == "e4m3mma" else lib

L = 14
M_CASES = [1, 3, 64, 65, 200, 1536]
FAMILIES = ["value", "e4m3"]
#: The rungs the mixed-rate tests read (tessera#694): one-rate wires at every
#: rate the kernel decodes and two-rate schedules at the GLM rungs --
#: q256 832 (3.25: rates 3/4), 928 (3.625), 1088 (4.25: 4/5), 1152 (4.5) --
#: plus the two-rate 7/8 and 1/2 extremes.  256 columns realise every one of
#: them exactly (``bresenham_rate_schedule`` refuses a rung it cannot).
Q256_CASES = [256, 512, 768, 1024, 1280, 1536, 1792, 2048, 384, 832, 928, 1088, 1152, 1920]
#: The value family's dense rungs above rate 8 (tessera#750 item 4): every
#: one-run rate 9..14 (q256 2304..3584) and every adjacent pair from 8/9 to
#: 13/14 at its midpoint -- the rate-8 low run of 2176 is the only pair whose
#: low rate the routed launches also read.  The E4M3 grids' codes are 8 bits,
#: so these are value-only.
VALUE_DENSE_Q256 = [2304, 2560, 2816, 3072, 3328, 3584, 2176, 2432, 2688, 2944, 3200, 3456]


def _sched(cols, q256, cap=8):
    """The grammar's Bresenham schedule for ``q256`` over ``cols`` columns
    (cap 8 by default: the packer's range on both families, so the value
    family's rungs are read too; 14 for the value family's rungs above 8)."""
    from fractions import Fraction

    return bresenham_rate_schedule(Fraction(q256, 256), cols, cap=cap)


def _init(cols, seed):
    return torch.randint(0, 1 << L, (cols,), generator=torch.Generator().manual_seed(seed),
                         dtype=torch.int32)


def _inputs(family, m, cols, seed):
    """``(x bf16, the A operand the route hands the kernel, a_scale or None)``."""
    x = torch.randn(m, cols, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(seed)).bfloat16()
    if family == "e4m3":
        xq, a = _quant(x)
        return x, xq.contiguous(), a.reshape(-1).contiguous().float()
    return x, x.contiguous(), None


def _split(role, m):
    """The K split the one-role launch runs at ``m`` rows (``dense_k_split``:
    the reduce launch's bandwidth model)."""
    sms = rf._sm_count(torch.cuda.current_device())
    return rf.dense_k_split(m, role.rows, role.cols, sms, fixup=False, tile_words=role.tile_words,
                            library=role.library)


def _fused(role, xq, a, out=None, counter=None):
    m = int(xq.shape[0])
    if out is None:
        out = torch.empty(m, role.rows, dtype=torch.bfloat16, device="cuda")
    if counter is None:
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    rf.dense_forward(role, xq, a, out, counter)
    return out


def _triton(bundle, xq, a):
    return bundle(xq, a) if a is not None else bundle(xq)


# --- the kernel against the definition and the Triton lane ------------------------

@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("m", M_CASES)
def test_dense_forward_matches_the_definition_and_the_triton_lane(family, m):
    expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    assert (role.rows, role.cols, role.fp8) == (ROWS, COLS, family == "e4m3")
    _x, xq, a = _inputs(family, m, COLS, 900 + m)
    fused = _fused(role, xq, a)
    assert fused.shape == (m, ROWS) and fused.dtype == torch.bfloat16
    # The Triton lane computes the same function of the same wire in another
    # accumulation order: parity is bound-limited, not bitwise.
    s = _split(role, m)
    _within(fused, _bound(expert, family, xq, a, s), f"{family} M={m} S={s}",
            triton=_triton(bundle, xq, a))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_the_k_split_model_picks_both_regimes_and_both_are_exact(family):
    """``dense_k_split`` splits K when the items leave SMs idle (decode) and
    runs one pass once they fill whole waves (prefill), at the first one-pass
    M this device reaches rather than a fixed M, under either launch shape's
    model: the reduce launch's bandwidth model runs to ``dense_split_max``
    (tessera#805), the fixup launch's makespan model to
    ``dense_fixup_split_max``.  The one-role launch is exact in both regimes."""
    sms = rf._sm_count(torch.cuda.current_device())
    n_blocks = ROWS // rf.BN
    one_pass_m = rf.BM * -(-sms // n_blocks)
    assert -(-one_pass_m // rf.BM) * n_blocks >= sms
    for fixup, most in ((False, rf.dense_split_max(COLS)), (True, rf.dense_fixup_split_max(COLS))):
        split = rf.dense_k_split(1, ROWS, COLS, sms, fixup=fixup)
        assert 1 < split <= most, (split, sms, fixup)
        assert rf.dense_k_split(one_pass_m, ROWS, COLS, sms, fixup=fixup) == 1
        assert rf.dense_k_split(0, ROWS, COLS, sms, fixup=fixup) == 1
    expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    for m in (1, one_pass_m):
        _x, xq, a = _inputs(family, m, COLS, 77 + m)
        s = _split(role, m)
        _within(_fused(role, xq, a), _bound(expert, family, xq, a, s),
                f"{family} M={m} (S={s})")


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_dense_forward_reads_a_row_cuts_start_state(family):
    """A TP row shard of a column-parallel module starts its decode inside
    the wire (``has_init``); the kernel reads the same start state the
    definition oracle does."""
    expert, bundle = _role(family, init=_init(COLS, 41), seed=710)
    assert bundle.has_init
    role = rf.prepare_dense_role(bundle)
    assert int(role.has_init.item()) == 1
    for m in (1, 65):
        _x, xq, a = _inputs(family, m, COLS, 300 + m)
        s = _split(role, m)
        _within(_fused(role, xq, a), _bound(expert, family, xq, a, s),
                f"{family} M={m} S={s} with a start state", triton=_triton(bundle, xq, a))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_dense_two_runs_are_bitwise_equal(family):
    """Both regimes: the split-K reduce sums the partials in a fixed order and
    the one-pass epilogue rounds once; no atomics anywhere."""
    _expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    for m in (1, 200, 1536):
        _x, xq, a = _inputs(family, m, COLS, 21 + m)
        first = _fused(role, xq, a)
        for _ in range(3):
            assert torch.equal(_fused(role, xq, a), first), (family, m)


#: The rungs the dense CUDA-graph capture test replays (tessera#694): every
#: one-rate rung the dense lane reads, 1..8 (q256 256..2048), and the GLM
#: two-run tables 832 (3/4) and 1088 (4/5); 256 columns realise each exactly.
DENSE_CAPTURE_Q256 = [1024, 256, 512, 768, 1280, 1536, 1792, 2048, 832, 1088]


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", DENSE_CAPTURE_Q256)
def test_dense_forward_captures_and_replays_against_eager(family, q256):
    """The work counter is zeroed INSIDE the captured region and the partial
    workspace is a graph-pool allocation, so a replay starts a fresh work
    list; two replays equal the eager forward bitwise, and new inputs copied
    into the static buffers replay to the new answer.  At every rung of
    ``DENSE_CAPTURE_Q256``: the run pair, block descriptors, tile stride and
    slot are launch arguments and device tensors the graph holds, so a
    mixed-rate role replays exactly like the rate-4 one."""
    _capture_replays(family, q256)


@cuda
@pytest.mark.parametrize("family", ["value"], indirect=True)
@pytest.mark.parametrize("q256", VALUE_DENSE_Q256)
def test_dense_forward_captures_and_replays_above_rate_8(family, q256):
    """The value family's dense rungs above rate 8 (tessera#750 item 4)
    capture and replay like the rungs below it: the 20-, 24- and 28-word
    slots are launch arguments too."""
    _capture_replays(family, q256, cap=14)


def _capture_replays(family, q256, cap=8):
    rates = _sched(COLS, q256, cap)
    assert set(rates) <= set(rf.dense_rates(family)) and len(set(rates)) in (1, 2), \
        (q256, sorted(set(rates)))
    _expert, bundle = _role(family, rates=rates, seed=7500 + q256)
    assert rf.fused_dense_window_supported(bundle) is None, (family, q256)
    role = rf.prepare_dense_role(bundle)
    m = 40                                   # split-K regime on any device
    _x, xq, a = _inputs(family, m, COLS, 31)
    eager = _fused(role, xq, a)
    out = torch.empty_like(eager)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            _fused(role, xq, a, out, counter)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _fused(role, xq, a, out, counter)
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
    _x2, xq2, a2 = _inputs(family, m, COLS, 32)
    xq.copy_(xq2)
    if a is not None:
        a.copy_(a2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, _fused(role, xq2, a2))


# --- the GLM dense role shapes -----------------------------------------------------

#: The dense Linears of GLM-5.3 as the kernel sees each one (rows x cols, cols
#: = K): the whole down and gate/up projections, and their TP2 halves -- the
#: down projection is row-parallel, so a rank holds a column cut (K / 2); the
#: gate/up projection is column-parallel, so a rank holds a row cut, which
#: starts its decode inside the wire (``has_init``).  6144 is the K > 4096 case.
GLM_ROLE_SHAPES = [
    pytest.param("dense_down", 4096, 6144, False, id="dense_down-4096x6144"),
    pytest.param("dense_gate_up", 12288, 4096, False, id="dense_gate_up-12288x4096"),
    pytest.param("dense_down_tp2_column_cut", 4096, 3072, False, id="dense_down_tp2-4096x3072"),
    pytest.param("dense_gate_up_tp2_row_cut", 6144, 4096, True, id="dense_gate_up_tp2-6144x4096"),
]
GLM_M_CASES = [1, 3, 64, 512, 2048]
# The bound model lives in ``tests/fused_bound.py`` (shared with the routed and
# grouped tests); these names keep this file's statements readable.
_gamma, _bf16_ulp, _fp64_weight = fb.gamma, fb.bf16_ulp, fb.fp64_weight


def _glm_bound(family, a64, w64, k, s):
    """``(r, bound)``: the fp64 reference and the per-element bound on
    ``|fused - r|`` stated in the test's docstring (``fused_bound.dense_bound``)."""
    return fb.dense_bound(family, a64, w64, k, s)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("role_name,rows,cols,row_cut", GLM_ROLE_SHAPES)
def test_dense_forward_on_the_glm_role_shapes(role_name, rows, cols, row_cut, family):
    """The fused lane at the real GLM dense shapes, rate 4 in every column
    (the ``[[4, 0, cols, 0]]`` run table), against the fp64 reference of the
    same quantised inputs and against the Triton lane, per output element.

    THE BOUND (derived from the dtypes; nothing fitted).  The kernel sums K
    exact fp32 products (bf16 x bf16 and e4m3 x e4m3 both are) -- as S fp32
    partials summed in a fixed order when it splits K, S =
    ``routed_fused.dense_k_split(m, rows, cols, sms, fixup=False)`` -- charging one fp32
    ulp per accumulation step so a truncating tensor-core adder is covered;
    Each family then applies its row scale in FP32.
    E4M3 also applies the activation scale before the row scale.
    The result has one BF16 conversion. With ``Sigma = sum_k |a_k w_k|``
    over the scaled FP64 operands and ``gamma(n, u) = n u / (1 - n u)``:

        E_acc = gamma(K + S + 2, 2^-23) * Sigma + gamma(K, 2^-53) * Sigma
        E_pre = E_acc + gamma(1, 2^-24) * (|r| + E_acc)       (value)
        E_pre = E_acc + gamma(2, 2^-24) * (|r| + E_acc)       (e4m3)
        |fused - r| <= E_pre + ulp_bf16(|r| + E_pre) / 2

    ``gamma(2, 2^-24)`` is the stated ``2^-23 |y|`` for the two epilogue
    multiplies; the ``2^-53`` term is the fp64 reference's own dot; the half
    ulp is taken at ``|r| + E_pre``, the largest magnitude the pre-rounding
    fp32 value can have, so a straddled binade cannot undershoot it.

    THE TRITON COMPARISON.  The Triton lane sums the same K exact products in
    one pass (no split, S = 1) with the same epilogue, so its own bound is at
    most the fused one, and ``|fused - triton| <= 2 E_pre + ulp_bf16(|r| +
    E_pre)`` -- one bf16 ulp plus ``2 gamma Sigma`` (plus the two epilogue
    terms on E4M3) -- asserted per element and reported in bf16 ulps of y.
    """
    init = _init(cols, 4200 + rows // 128) if row_cut else None
    expert, bundle = _role(family, rows=rows, cols=cols, seed=720 + rows // 128 + cols // 32,
                           init=init)
    assert bool(bundle.has_init) == row_cut
    assert rf.fused_dense_window_supported(bundle) is None
    role = rf.prepare_dense_role(bundle)
    assert (role.rows, role.cols, int(role.has_init.item())) == (rows, cols, int(row_cut))
    sms = rf._sm_count(torch.cuda.current_device())
    w64 = _fp64_weight(expert, family)
    failures = []
    for m in GLM_M_CASES:
        s = rf.dense_k_split(m, rows, cols, sms, fixup=False, library=role.library)
        _x, xq, a = _inputs(family, m, cols, 1300 + m)
        a64 = xq.double() * a.double()[:, None] if family == "e4m3" else xq.double()
        r, bound = _glm_bound(family, a64, w64, cols, s)
        fused = _fused(role, xq, a)
        triton = _triton(bundle, xq, a)
        assert fused.shape == triton.shape == (m, rows)
        d_fused = (fused.double() - r).abs()
        d_triton = (triton.double() - r).abs()
        d_ft = (fused.double() - triton.double()).abs()
        bound_ft = 2.0 * bound
        ulp_y = _bf16_ulp(r.abs())
        row_unit = _bf16_ulp(r.abs().amax(dim=-1, keepdim=True))
        facts = {
            "fused_over_bound": float((d_fused / bound).max()),
            "triton_over_bound": float((d_triton / bound).max()),
            "fused_vs_triton_over_bound": float((d_ft / bound_ft).max()),
            "fused_vs_triton_ulps_of_y": float((d_ft / ulp_y).max()),
            "fused_vs_triton_ulps_of_row_max": float((d_ft / row_unit).max()),
            "violations": (int((d_fused > bound).sum()), int((d_triton > bound).sum()),
                           int((d_ft > bound_ft).sum())),
        }
        print(f"GLM-ROLE-SHAPE {role_name} {rows}x{cols} K={cols} {family} M={m} S={s} "
              f"fused/bound={facts['fused_over_bound']:.4f} "
              f"triton/bound={facts['triton_over_bound']:.4f} "
              f"fused-vs-triton/bound={facts['fused_vs_triton_over_bound']:.4f} "
              f"fused-vs-triton max {facts['fused_vs_triton_ulps_of_y']:.2f} bf16 ulps of y "
              f"({facts['fused_vs_triton_ulps_of_row_max']:.2f} of the row max) "
              f"violations(fused,triton,pair)={facts['violations']}")
        if any(facts["violations"]):
            failures.append((m, s, facts))
    assert not failures, f"{role_name} {rows}x{cols} {family}: bound exceeded at {failures}"


# --- the served module -----------------------------------------------------------

def _encode_module(family, roles, cols, q256=1024, seed=0):
    """Encode the roles and return the blob, scheme and FP64 effective weights.

    Each family keeps raw decoded values and its FP32 row scale separate.
    The reference multiplies these operands in FP64 without a BF16 conversion.
    """
    fused, export, stock, decode, alphabet = _tessera()
    torch.manual_seed(seed)
    blobs, refs = [], []
    for i, (name, rows) in enumerate(roles):
        w = torch.randn(rows, cols, device="cuda") * 0.02
        w[: max(1, rows // 8)] *= 2.0 ** (i + 1)
        grid = alphabet.E4M3_GRID if family == "e4m3" else alphabet.BF16_GRID
        exported, unit, forests = export.encode_linear_planes(
            w.contiguous(), grid=grid, q256=q256, name=name, verify=False)
        if family == "e4m3":
            tiles = stock.materialize_stock(unit, forests, export.DEFAULT_CODE)
            refs.append(tiles["weight"].to("cuda").double()
                        * tiles["weight_scale"].to("cuda").double().reshape(-1, 1))
        else:
            values, scale = decode.materialize_bf16(unit, forests, export.DEFAULT_CODE)
            refs.append(values.to("cuda").double() * scale.to("cuda").double()[:, None])
        blobs.append((name, rows, exported.blob))
    blob = fused.pack_fused(blobs)
    scheme = _scheme(family, sum(r for _, r in roles), cols, roles, len(blob), q256)
    return blob, scheme, torch.cat(refs)


def _served(module, family, xq, x, a):
    return module.apply(xq, a) if family == "e4m3" else module.apply(x)


def _module_bound(family, ref_w, xq, x, a):
    """``(r, bound)`` for a served module over the fp64 weight ``ref_w``: each
    role's rows run with a K split of at most ``dense_split_max(cols)`` (the
    default bandwidth model's range; the makespan model's,
    ``dense_fixup_split_max(cols)``, is inside it), and the bound grows with
    ``S``, so that split bounds every role on the fused lane under either
    setting, and the Triton lane's one pass (``S = 1``) with it."""
    cols = int(ref_w.shape[1])
    a64 = _a64(family, xq, a) if family == "e4m3" else x.double()
    return fb.dense_bound(family, a64, ref_w, cols, rf.dense_split_max(cols))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_the_served_module_takes_the_fused_lane_and_serves_two_roles(family, monkeypatch):
    """The lane is decided once per module at load; a two-role (gate/up)
    module is served by one op into column slices of one output, its launch
    pair is the fused one under the family's decoder, and the Triton lane
    built over the same bytes under the opt-out gives the same answer within
    a bf16 straddle and names the reason it was kept."""
    from tessera.serving import telemetry
    from tessera.serving.native_window import LANE_FUSED, LANE_TRITON
    from tessera.serving.scheme import FUSED_WINDOW_DENSE_SYMBOL, WINDOW_GEMM_SYMBOL

    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE, raising=False)
    roles = [("gate_proj", 256), ("up_proj", 128)]
    blob, scheme, ref_w = _encode_module(family, roles, cols=256, seed=5)
    module = _module(blob, scheme)
    assert module.lane == LANE_FUSED and module.lane_reason is None
    library = rf.library_for(family)
    decoder = {"e4m3": telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE,
               "e4m3mma": telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA,
               "value": telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16}[library]
    assert module.launch_pair == (FUSED_WINDOW_DENSE_SYMBOL, decoder)
    table_dtype, table_bytes = (torch.uint8, 1) if library == "e4m3mma" else (torch.int16, 2)
    assert (module.symbol, module.decoder) == module.launch_pair
    assert module.role_names == ("gate_proj", "up_proj")
    named = dict(module.named_tensors())
    for index, facts in enumerate(module.layout_facts()):
        assert named[f"roles.{index}.fused_table16"].shape == (1, rf.TABLE_ENTRIES)
        assert named[f"roles.{index}.fused_table16"].dtype == table_dtype
        # An encoded unit carries a start register whole or cut (all zero for
        # a whole unit -- ``has_history`` false -- and the kernel reads it
        # through the same flag the Triton bundle sets, ``has_init``).
        flag = int(named[f"roles.{index}.fused_has_init"].item())
        assert flag in (0, 1) and flag >= int(facts.has_history)
        assert named[f"roles.{index}.init"].shape == (1, 256)
        for retired in ("table", "codes", "native", "runs", "perm"):
            assert f"roles.{index}.{retired}" not in named
    for m in (1, 5, 64, 129):
        x, xq, a = _inputs(family, m, 256, 500 + m)
        got = _served(module, family, xq, x, a)
        assert got.shape == (m, 384) and got.dtype == torch.bfloat16
        _within(got, _module_bound(family, ref_w, xq, x, a),
                f"{family} module M={m} vs the materialised reference")
    monkeypatch.setenv(rf.ENV_TOGGLE_DENSE, "0")
    twin = _module(blob, scheme)
    assert twin.lane == LANE_TRITON
    e4m3_decoder = (telemetry.DECODER_NATIVE_WINDOW_GEMM_F16 if torch.cuda.get_device_capability() < (8, 9)
                    else telemetry.DECODER_NATIVE_WINDOW_GEMM)
    assert twin.launch_pair == (WINDOW_GEMM_SYMBOL, e4m3_decoder if family == "e4m3"
                                else telemetry.DECODER_NATIVE_WINDOW_GEMM_BF16)
    assert twin.lane_reason == f"role 'gate_proj': disabled by {rf.ENV_TOGGLE_DENSE}=0"
    for m in (1, 129):
        x, xq, a = _inputs(family, m, 256, 600 + m)
        _within(_served(module, family, xq, x, a), _module_bound(family, ref_w, xq, x, a),
                f"{family} module M={m} over the same bytes",
                triton=_served(twin, family, xq, x, a))
    # On LANE_FUSED, Triton-only planes (table, codes, native, runs, perm) are
    # retired and replaced by the composed table (16-bit, or E4M3 bytes on
    # e4m3mma), has_init flag, run pair (8 int32) and block descriptors
    # (BDESC_INTS int32 per 32 columns) per role (tessera#694, tessera#2257).
    fused_extra = rf.TABLE_ENTRIES * table_bytes + 4 + 8 * 4 + (256 // 32) * rf.BDESC_INTS * 4
    triton_table = rf.TABLE_ENTRIES * (2 if family == "value" else 1) + (256 if family == "e4m3" else 0)
    expected_delta = sum(
        fused_extra - (triton_table + len(set(facts.rates)) * 16 + 256 * 4)
        for facts in module.layout_facts()
    )
    assert module.packed_bytes() - twin.packed_bytes() == expected_delta
    assert not any(name.endswith(("fused_table16", "fused_has_init"))
                   for name, _ in twin.named_tensors())


@cuda
@pytest.mark.parametrize("family", ["value"], indirect=True)
@pytest.mark.parametrize("q256", [2304, 2432, 3456, 3584])
def test_an_encoded_bf16_module_above_rate_8_takes_the_fused_lane(family, q256, monkeypatch):
    """tessera#750 item 4, end to end: a BF16 module encoded at a rung above
    rate 8 loads through ``prepare_window_compact`` at the dense bound, takes
    the fused dense launch, and serves within the derived bound of its
    materialised weight on both lanes.  The same wire at the routed stacks'
    bound (``WINDOW_GEMM_RATE_MAX``) is refused by name."""
    from tessera.compact_prep import (DENSE_WINDOW_RATE_MAX, WINDOW_GEMM_RATE_MAX,
                                      prepare_window_compact)
    from tessera.errors import GrammarError as Refusal
    from tessera.serving.native_window import LANE_FUSED, LANE_TRITON
    from tessera.serving.scheme import parse_compact_blob_for_scheme, validate_tessera_scheme

    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE, raising=False)
    roles = [("gate_proj", 256), ("up_proj", 128)]
    blob, scheme, ref_w = _encode_module(family, roles, cols=256, q256=q256, seed=11)
    module = _module(blob, scheme)
    assert module.lane == LANE_FUSED and module.lane_reason is None, module.lane_reason
    assert all(max(f.rates) > 8 for f in module.layout_facts()), q256
    monkeypatch.setenv(rf.ENV_TOGGLE_DENSE, "0")
    twin = _module(blob, scheme)
    assert twin.lane == LANE_TRITON
    for m in (1, 64, 129):
        x, xq, a = _inputs(family, m, 256, 800 + m)
        _within(_served(module, family, xq, x, a), _module_bound(family, ref_w, xq, x, a),
                f"q256={q256} module M={m}", triton=_served(twin, family, xq, x, a))
    declared = validate_tessera_scheme(scheme, "test")
    compact = parse_compact_blob_for_scheme(blob, scheme, "test", device="cuda")
    _name, wire = compact[0]
    assert DENSE_WINDOW_RATE_MAX == 14 and WINDOW_GEMM_RATE_MAX == 8, declared
    unit = prepare_window_compact(wire, device="cuda", family="value", rate_max=DENSE_WINDOW_RATE_MAX)
    assert max(unit.rep.rates) == -(-q256 // 256)
    with pytest.raises(Refusal, match=r"outside this lane's window GEMM rates 1\.\.8"):
        prepare_window_compact(wire, device="cuda", family="value")


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_a_module_the_predicate_refuses_keeps_the_triton_lane_and_says_why(family, monkeypatch):
    from tessera.serving.native_window import LANE_TRITON
    from tessera.serving.scheme import WINDOW_GEMM_SYMBOL

    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE, raising=False)
    blob, scheme, ref_w = _encode_module(family, [("weight", 190)], cols=256, seed=9)
    module = _module(blob, scheme)
    assert module.lane == LANE_TRITON
    assert module.lane_reason == (
        f"role 'weight': 190 rows; the dense identity needs a multiple of {rf.DENSE_ROW_QUANTUM}")
    assert module.launch_pair[0] == WINDOW_GEMM_SYMBOL
    x, xq, a = _inputs(family, 7, 256, 61)
    _within(_served(module, family, xq, x, a), _module_bound(family, ref_w, xq, x, a),
            f"{family} 190-row module on the Triton lane")


# --- the predicate ---------------------------------------------------------------

@cuda
def test_the_predicate_refuses_by_name():
    _e, ok = _role("value")
    assert rf.fused_dense_window_supported(ok) is None
    _e, ok8 = _role("e4m3")
    assert rf.fused_dense_window_supported(ok8) is None
    _e, short = _role("value", rows=190)
    assert rf.fused_dense_window_supported(short) == \
        f"190 rows; the dense identity needs a multiple of {rf.DENSE_ROW_QUANTUM}"
    # an N-tail (the last 128-row block partial) is admitted since tessera#750 WP2
    _e, tail = _role("value", rows=160)
    assert rf.fused_dense_window_supported(tail) is None
    _e, narrow = _role("value", cols=64)
    assert rf.fused_dense_window_supported(narrow) == \
        f"64 columns; the kernel needs a multiple of {rf.BK} and at least {rf.MIN_COLS}"
    # two rates (the two bracketing a root) are read since contract v45 (#694)
    _e, mixed = _role("value", rates=tuple(3 if c % 2 else 4 for c in range(COLS)))
    assert rf.fused_dense_window_supported(mixed) is None
    # the value family's dense launch reads every rate its 14-bit window holds
    # (tessera#750 item 4); the E4M3 family's stops at 8, its grid's code width
    assert rf.dense_rates("value") == tuple(range(1, 15)) and rf.dense_rates("e4m3") == rf.RATES
    _e, r14 = _role("value", rates=(14,) * COLS)
    assert rf.fused_dense_window_supported(r14) is None
    _e, r9 = _role("e4m3", rates=(9,) * COLS)
    assert rf.fused_dense_window_supported(r9) == \
        f"first run (9, 0, {COLS}, 0) is not (rate in 1..8, 0, n, 0)"
    # three rates are not a grammar schedule; the kernel reads one run pair
    _e, three = _role("value", rates=tuple((2, 3, 4)[c % 3] for c in range(COLS)))
    assert "3 runs" in rf.fused_dense_window_supported(three)
    # a column order that is not the packer's stable (rate, column) sort
    shuffled = torch.tensor([1, 0] + list(range(2, COLS)), dtype=mixed.perm.dtype,
                            device=mixed.perm.device)
    assert "ascending column order" in rf.fused_dense_window_supported(
        dataclasses.replace(mixed, perm=shuffled))
    assert "not a permutation" in rf.fused_dense_window_supported(
        dataclasses.replace(mixed, perm=torch.zeros_like(mixed.perm)))
    # a tile stride the run table does not produce
    assert "tile_words" in rf.fused_dense_window_supported(
        dataclasses.replace(mixed, tile_words=int(mixed.tile_words) + 16))
    _e, unattested = _role("e4m3", quantizer=None)
    assert rf.fused_dense_window_supported(unattested) == \
        "the role was prepared without the native activation quantizer"
    with pytest.raises(GrammarError, match="refuses this role"):
        rf.prepare_dense_role(short)


def test_the_opt_out_is_read_before_any_role_fact(monkeypatch):
    monkeypatch.setenv(rf.ENV_TOGGLE_DENSE, "0")
    assert rf.fused_dense_window_enabled() is False
    assert rf.fused_dense_window_supported(object()) == f"disabled by {rf.ENV_TOGGLE_DENSE}=0"
    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE)
    assert rf.fused_dense_window_enabled() is True


def test_the_reduce_launch_split_prices_whole_waves():
    """tessera#2660: a persistent grid of ``sms`` CTAs runs ``S * items0`` items in
    ``ceil(S * items0 / sms)`` waves, and a partial last wave costs a whole wave.
    Qwen4-35B-A3B's ``q_proj`` role (8192 x 2048, q256 1088, two terms) is 64
    items at decode: one pass is two waves on GB10's 48 SMs, the second one
    third full; three splits are four full waves of a third of an item. GB10 job
    f6rpouxXR5R measured 90.1 us at S = 3 and 112.6 us at S = 1 for M = 1."""
    tile_words = 16 * 2048 * 1088 // 256
    assert rf.dense_k_split(1, 8192, 2048, 48, fixup=False, tile_words=tile_words, two_term=True) == 3


def test_the_unsplit_launch_is_priced_at_its_wide_superblock(monkeypatch):
    """tessera#2660: from M = 65 the unsplit one-term E4M3 launch decodes each block once at 128 routes, a
    split one once per 64.  GB10 (Flux f6sAm4X8xby), 4096 x 6144, M = 65: 167.9 us unsplit, 244.8 us at S = 2."""
    monkeypatch.delenv(rf.ENV_WIDE, raising=False)
    n, k, m, launched = 4096, 6144, 65, []
    monkeypatch.setattr(rf, "_ext", lambda library: types.SimpleNamespace(
        dense_forward=lambda *a: launched.append(a[13])))
    monkeypatch.setattr(rf, "_sm_count", lambda index: 48)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    role = rf.FusedDenseWindowRole(
        family="e4m3", rows=n, cols=k, words=None, table16=torch.zeros(1, dtype=torch.uint8), init=None,
        has_init=None, wscale=None, runs=None, bdesc=None, tile_words=16 * k * 1088 // 256, slot_words=12)
    rf.dense_forward(role, torch.zeros(m, k), torch.ones(m), torch.empty(m, n), torch.zeros(1))
    assert launched == [1]


def test_the_two_term_reduce_launch_is_priced_at_its_library_superblock(monkeypatch):
    """tessera#2673: the two-term reduce launch (``dense_forward_t2``) prices ``S = 1`` at its own library's
    superblock.  4096 x 6144 at q256 1088 is 32 blocks of ``wire / 32 = 417,792`` B; at M = 33 the E4M3
    instruction runs 128 routes (64 two-term rows), so ``S = 1`` is 32 items, one wave on 48 SMs.  The f16
    instruction has no wide superblock: 64 items at ``S = 1`` take two waves, and the bandwidth model's
    minimum is ``S = 3`` (4 waves of 139,264 B + 7,300 B items, plus the fp32 pair partials)."""
    monkeypatch.delenv(rf.ENV_WIDE, raising=False)
    n, k, m, launched = 4096, 6144, rf.BM_T2 + 1, []
    monkeypatch.setattr(rf, "_ext", lambda library: types.SimpleNamespace(
        dense_forward_roles_t2=lambda *a: launched.append((a[12], a[16]))))
    monkeypatch.setattr(rf, "_sm_count", lambda index: 48)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for table in (torch.uint8, torch.int16):
        role = rf.FusedDenseWindowRole(
            family="e4m3", rows=n, cols=k, words=None, table16=torch.zeros(1, dtype=table), init=None,
            has_init=None, wscale=None, runs=None, bdesc=None, tile_words=16 * k * 1088 // 256, slot_words=12)
        rf.dense_forward_t2(role, torch.zeros(2, m, k), torch.ones(2, m), torch.empty(m, n), torch.zeros(1))
    assert launched == [(1, rf.BM_WIDE), (3, rf.BM)]


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
@pytest.mark.parametrize("cols", [4096, 6144])
def test_the_module_launch_prices_its_unsplit_wide_superblock(two_term, cols, monkeypatch):
    """tessera#2671: the module launch (``fixup``) on the E4M3 instruction's library runs ``S = 1`` at
    the wide superblock from M = 65 (one term) or M = 33 (two terms), so its makespan prices that width.
    A 4096-row role is 32 blocks: 32 wide items are one wave on GB10's 48 SMs, and no split streams less
    per SM in whole waves.  One step below the boundary, and on the E4M3 library without the width, the
    launch runs 64 routes and the 64-route model prices it."""
    monkeypatch.delenv(rf.ENV_WIDE, raising=False)
    n, launched = 4096, []
    monkeypatch.setattr(rf, "_ext", lambda library: types.SimpleNamespace(
        dense_forward_roles=lambda *a: launched.append((a[13], a[17])),
        dense_forward_roles_t2=lambda *a: launched.append((a[12], a[16]))))
    monkeypatch.setattr(rf, "_sm_count", lambda index: 48)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    tile_words, edge = 16 * cols * 1088 // 256, (rf.BM_T2 if two_term else rf.BM) + 1
    for table, m in ((torch.uint8, edge), (torch.uint8, edge - 1), (torch.int16, edge)):
        role = rf.FusedDenseWindowRole(
            family="e4m3", rows=n, cols=cols, words=None, table16=torch.zeros(1, dtype=table), init=None,
            has_init=None, wscale=None, runs=None, bdesc=None, tile_words=tile_words, slot_words=12)
        if two_term:
            rf.dense_forward_roles_t2([role], torch.zeros(2, m, cols), torch.ones(2, m), torch.empty(m, n))
        else:
            rf.dense_forward_roles([role], torch.zeros(m, cols), torch.ones(m), torch.empty(m, n))
    narrow = [(rf.dense_k_split_makespan(m, n, cols, 48, tile_words=tile_words, two_term=two_term), rf.BM)
              for m in (edge - 1, edge)]
    assert launched == [(1, rf.BM_WIDE), *narrow]


@pytest.mark.parametrize("wide", ["auto", "0", "1"])
def test_the_module_launch_splits_only_where_each_sm_streams_less(wide, monkeypatch):
    """tessera#2671: the in-kernel fixup's split is taken only where each SM streams fewer K chunks in
    whole waves than the unsplit launch at the superblock ``_dense_roles`` runs (``superblock_rows``,
    under every ``TESSERA_ROUTED_FUSED_WIDE``): ``ceil(items(S) / sms) * ceil(nk / S) < ceil(items(1) /
    sms) * nk``.  Whatever the fixed and partial costs, a split that breaks this costs at least one pass."""
    if wide == "auto":
        monkeypatch.delenv(rf.ENV_WIDE, raising=False)
    else:
        monkeypatch.setenv(rf.ENV_WIDE, wide)
    sms = 48

    def waves(m, rows, s, bm, two_term):
        return -(-(s * -(-rows // rf.BN) * -(-m // (bm // 2 if two_term else bm))) // sms)

    for library in rf.LIBRARIES:
        for rows, cols in ((4096, 4096), (4096, 6144), (256, 4096), (8192, 1536), (4096, 2048)):
            nk = cols // rf.BK
            for two_term in (False, True):
                for m in (*range(1, 160), 256, 512):
                    got = rf.dense_k_split(m, rows, cols, sms, fixup=True, tile_words=16 * cols * 1088 // 256,
                                           two_term=two_term, library=library)
                    bm1 = rf.superblock_rows(library, 2, m, dense=True, two_term=two_term)
                    assert 1 <= got <= rf.dense_fixup_split_max(cols)
                    assert got == 1 or (waves(m, rows, got, rf.BM, two_term) * -(-nk // got)
                                        < waves(m, rows, 1, bm1, two_term) * nk), (library, m, rows, cols, got)


def test_the_reduce_launch_k_split_is_the_bandwidth_model():
    """Pure arithmetic: for a launch whose split the reduce kernel sums, ``dense_k_split`` is the bandwidth
    model inside ``dense_split_max`` (tessera#805).  Whatever the fixed and partial costs, it splits only where
    each SM streams less in whole waves (tessera#2660): ``ceil(items(S) / sms) / S < ceil(items(1) / sms)``,
    the unsplit items at the library's own superblock."""
    sms = 48

    def split(*args, **kw):
        return rf.dense_k_split(*args, fixup=False, **kw)

    def waves(m, rows, s, bm):
        return -(-(s * -(-rows // rf.BN) * -(-m // bm)) // sms)

    for model in (split, rf.dense_k_split_bandwidth):
        assert model(0, 256, 4096, sms) == 1
        assert model(8192, 256, 4096, sms) == 1
        assert model(1, 6144, 4096, sms) == 1          # 48 blocks: every SM busy
    # The GLM-5.3 dense roles per TP2 rank (the four MLP shapes, the KDA
    # input module's roles, f_b) and the shapes the earlier test restated.
    shapes = ((256, 4096), (4096, 2048), (4096, 4096), (2048, 4096), (4096, 6144), (12288, 4096),
              (128, 128), (6144, 4096), (1024, 4096), (4096, 1024), (32, 4096), (64, 4096), (4096, 128))
    for rows, cols in shapes:
        for m in (*range(1, 257), 512, 2048, 2049, 8192):
            got = split(m, rows, cols, sms)
            assert got == rf.dense_k_split_bandwidth(m, rows, cols, sms)
            assert 1 <= got <= rf.dense_split_max(cols)
            assert got == 1 or waves(m, rows, got, rf.BM) / got < waves(m, rows, 1, rf.BM), (m, rows, cols, got)
            wide = split(m, rows, cols, sms, library="e4m3mma")
            bm1 = rf.superblock_rows("e4m3mma", 2, m, dense=True)
            assert wide == 1 or waves(m, rows, wide, rf.BM) / wide < waves(m, rows, 1, bm1), (m, rows, cols, wide)
            # the wire is the role's own words per tile: rate 4 restates the default
            assert split(m, rows, cols, sms, tile_words=64 * cols) == got
    # The reduce launch's model is cut at dense_split_max (tessera#805), not
    # at the in-kernel fixup's tighter dense_fixup_split_max.
    assert split(1, 32, 4096, sms) <= rf.dense_split_max(4096)
    assert split(1, 4096, 128, sms) <= rf.dense_split_max(128)
    assert split(1, 256, 4096, sms) > 1
    light = split(32, 256, 4096, sms, tile_words=16 * 4096)
    heavy = split(32, 256, 4096, sms, tile_words=128 * 4096)
    assert light < split(32, 256, 4096, sms) < heavy, (light, heavy)
    assert split(1, 2048, 4096, sms) <= split(1, 256, 4096, sms)


@pytest.mark.parametrize("module_launch", ["0", "1"])
def test_the_launch_shape_selects_the_split_model_and_the_setting_only_the_e4m3_shape(module_launch,
                                                                                       monkeypatch):
    """A one-role launch of either family (the reduce kernel sums its split)
    takes the bandwidth model and a module launch (the fixup sums it) the
    makespan model, whatever ``TESSERA_DENSE_MODULE_LAUNCH`` says, so the
    setting moves the E4M3 launch shape and nothing on the value family.  The
    real entries launch into a recording library at a 512-row decode shape,
    where the two models pick 8 and 4.  The setting is refused unless 0 or 1."""
    monkeypatch.setenv(rf.ENV_DENSE_MODULE, module_launch)
    n, launched = 512, []
    monkeypatch.setattr(rf, "_ext", lambda library: types.SimpleNamespace(
        dense_forward=lambda *a: launched.append(a[13]), dense_forward_roles_t2=lambda *a: launched.append(a[12])))
    monkeypatch.setattr(rf, "_sm_count", lambda index: 48)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    value, e4m3 = (rf.FusedDenseWindowRole(
        family=f, rows=n, cols=n, words=None, table16=torch.zeros(1, dtype=t), init=None, has_init=None,
        wscale=None, runs=None, bdesc=None, tile_words=64 * n, slot_words=8)
        for f, t in (("value", torch.int16), ("e4m3", torch.uint8)))
    out, counter, codes, scales = torch.empty(1, n), torch.zeros(1), torch.zeros(2, 1, n), torch.ones(2, 1)
    rf.dense_forward(value, torch.zeros(1, n), None, out, counter)
    rf.dense_forward_t2(e4m3, codes, scales, out, counter)
    rf.dense_forward_roles_t2([e4m3], codes, scales, out)
    assert launched == [8, 8, 4] == [rf.dense_k_split_bandwidth(1, n, n, 48),
                                     rf.dense_k_split_bandwidth(1, n, n, 48, two_term=True),
                                     rf.dense_k_split_makespan(1, n, n, 48, two_term=True)]
    assert rf.dense_module_launch_enabled() is (module_launch == "1")
    for bad in ("2", "yes", ""):
        monkeypatch.setenv(rf.ENV_DENSE_MODULE, bad)
        with pytest.raises(GrammarError, match="TESSERA_DENSE_MODULE_LAUNCH"):
            rf.dense_module_launch_enabled()


@pytest.mark.parametrize("bad", ["2", "yes", ""])
def test_dense_op_refuses_bad_module_launch_on_value_family(bad, monkeypatch):
    """Value-family dense launches must still fail closed on a malformed TESSERA_DENSE_MODULE_LAUNCH."""
    from tessera.serving import native_window

    monkeypatch.setenv(rf.ENV_DENSE_MODULE, bad)
    called = []
    monkeypatch.setattr(rf, "_dense_forward", lambda *a, **kw: called.append(a))
    empty = torch.empty(0)
    with pytest.raises(GrammarError, match="TESSERA_DENSE_MODULE_LAUNCH"):
        native_window._run_dense(
            torch.zeros(1, 128, dtype=torch.bfloat16), None,
            [empty], [torch.zeros(1, dtype=torch.int16)], [empty], [False],
            [empty], [empty], [empty], [128], [1], [1], 128, False, two_term=False,
        )
    assert called == []


@pytest.mark.parametrize("two_term", [False, True])
def test_dense_module_launch_groups_mixed_rung_sibling_roles(two_term, monkeypatch):
    """#2941 (CUDA audit F-3): under TESSERA_DENSE_MODULE_LAUNCH=1, sibling roles
    at distinct rungs group by contiguous (tile_words, slot_words) instead of raising,
    while uniform-rung sibling roles still fuse into a single launch."""
    from tessera.serving import native_window

    monkeypatch.setenv(rf.ENV_DENSE_MODULE, "1")
    calls = []

    def fake_forward(roles, x, a_scale, out, **options):
        assert options == dict(fixup=True, two_term=two_term)
        first = roles[0]
        for role in roles:
            if (role.cols, role.tile_words, role.slot_words) != (first.cols, first.tile_words, first.slot_words):
                raise ValueError("the roles of one launch share cols, tile_words and slot_words (one rung)")
        calls.append([(r.rows, r.tile_words, r.slot_words) for r in roles])
        off = 0
        for role in roles:
            out.narrow(1, off, role.rows).fill_(float(role.tile_words))
            off += role.rows

    monkeypatch.setattr(rf, "_dense_roles", fake_forward)
    if two_term:
        monkeypatch.setattr(
            rf, "quantize_e4m3_two_term_packed",
            lambda x, library=None: (torch.zeros(2, x.shape[0], x.shape[1], dtype=torch.uint8),
                                     torch.ones(2, x.shape[0], dtype=torch.float32)),
        )

    empty = torch.empty(0)
    u8 = torch.zeros(1, dtype=torch.uint8)
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    a_scale = None if two_term else torch.ones(2, dtype=torch.float32)

    # Mixed-rung q/k/v: q at tile_words=640, k and v both at tile_words=512 -> 2 launches ([q], [k, v]).
    out = native_window._run_dense(
        x, a_scale,
        [empty, empty, empty], [u8, u8, u8], [empty, empty, empty], [False, False, False],
        [empty, empty, empty], [empty, empty, empty], [empty, empty, empty],
        [128, 64, 64], [640, 512, 512], [8, 8, 8], 128, True, two_term=two_term,
    )
    assert calls == [[(128, 640, 8)], [(64, 512, 8), (64, 512, 8)]]
    assert out.shape == (2, 256)
    assert torch.all(out[:, :128] == 640.0)
    assert torch.all(out[:, 128:] == 512.0)

    # Uniform-rung q/k/v: still fuses into a single launch.
    calls.clear()
    out_uniform = native_window._run_dense(
        x, a_scale,
        [empty, empty, empty], [u8, u8, u8], [empty, empty, empty], [False, False, False],
        [empty, empty, empty], [empty, empty, empty], [empty, empty, empty],
        [128, 64, 64], [512, 512, 512], [8, 8, 8], 128, True, two_term=two_term,
    )
    assert calls == [[(128, 512, 8), (64, 512, 8), (64, 512, 8)]]
    assert torch.all(out_uniform == 512.0)


@pytest.mark.parametrize("model", [rf.dense_k_split_bandwidth, rf.dense_k_split_makespan])
def test_dense_split_reuses_a_bounded_cache(model):
    model.cache_clear()
    assert model(1, 6144, 4096, 48) == model(1, 6144, 4096, 48) == 1
    assert model.cache_info().hits == 1 and model.cache_info().maxsize is not None


@pytest.mark.parametrize("field", ["x", "a_scale"])
def test_dense_op_checks_borrowed_inputs_before_empty_return(field):
    from tessera.serving import native_window

    x, scale = torch.empty(0, 128), torch.empty(0)
    with pytest.raises(GrammarError, match=field + ".*negative view"):
        native_window._run_dense(x._neg_view() if field == "x" else x,
                                 scale._neg_view() if field == "a_scale" else scale,
                                 *([[]] * 10), 128, True, two_term=False)


def test_the_k_split_model_is_the_makespan_model():
    """Pure arithmetic: the integer minimiser, smaller ``S`` on a tie, of
    ``ceil(S items0 / sms) sms (item ceil(nk / S) / nk + c) + [S > 1] 2 S M N 4``
    over ``1 .. min(nk / (STAGES + 1), sms)``, restated here (``item`` the wire
    bytes of one 128-row block over all of K, ``c`` the measured per-item
    cost, ``items0`` over the launch's blocks: one role's, or the sum of a
    module's roles' when they share a launch)."""
    sms = 48
    assert rf.STAGES == 2
    for cols, most in ((4096, 42), (1536, 16), (512, 5), (256, 2), (128, 1), (6144, 64)):
        assert rf.dense_fixup_split_max(cols) == most

    def restated(m, rows, cols, words=None, blocks=None):
        if m <= 0:
            return 1
        items0 = -(-m // rf.BM) * (-(-rows // rf.BN) if blocks is None else blocks)
        nk = cols // rf.BK
        item = rf.BN * (64 * cols if words is None else words) * 4 / 512

        def t(s):
            waves = -(-(s * items0) // sms)
            return (waves * sms * (item * -(-nk // s) / nk + rf.DENSE_ITEM_FIXED_BYTES)
                    + (2.0 * s * m * rows * 4 if s > 1 else 0.0))

        return min(range(1, max(1, min(nk // (rf.STAGES + 1), sms)) + 1), key=lambda s: (t(s), s))

    assert rf.dense_k_split_makespan(0, 256, 4096, sms) == 1
    assert rf.dense_k_split_makespan(8192, 256, 4096, sms) == 1
    assert rf.dense_k_split_makespan(1, 6144, 4096, sms) == 1          # 48 items: one full wave
    for m, rows, cols in ((1, 256, 4096), (1, 4096, 2048), (8, 4096, 4096), (64, 2048, 4096),
                          (200, 4096, 6144), (1, 12288, 4096), (3, 128, 128), (1, 8192, 1536),
                          (1, 512, 4096), (1, 32, 4096), (1, 4096, 128)):
        got = rf.dense_k_split_makespan(m, rows, cols, sms)
        assert got == restated(m, rows, cols), (m, rows, cols, got)
        assert 1 <= got <= rf.dense_fixup_split_max(cols)
        # the wire is the role's own words per tile: rate 4 restates the default
        assert rf.dense_k_split_makespan(m, rows, cols, sms, tile_words=64 * cols) == got
    for words in (16 * 4096, 128 * 4096):
        assert rf.dense_k_split_makespan(32, 256, 4096, sms, tile_words=words) == restated(32, 256, 4096, words)
    assert rf.dense_k_split_makespan(1, 256, 4096, sms) > 1
    # The wave count decides: 32 items (a 4096-row role at decode) split
    # three ways fill two waves exactly, where two ways leave the second wave
    # a third full and cost as much as one pass (tessera#750).
    assert rf.dense_k_split_makespan(1, 4096, 4096, sms) == 3
    # 64 items (q_b, 8192 rows) are two waves at S = 1 for 1.33 waves of work.
    assert rf.dense_k_split_makespan(1, 8192, 1536, sms) == 3
    # the wire's bytes move the optimum: at M = 32 x 256 x 4096 (2 items)
    # rate 1 (16 words per column per tile), rate 4 and rate 8 pick three
    # splits, heavier wire for more
    light = rf.dense_k_split_makespan(32, 256, 4096, sms, tile_words=16 * 4096)
    heavy = rf.dense_k_split_makespan(32, 256, 4096, sms, tile_words=128 * 4096)
    assert light < rf.dense_k_split_makespan(32, 256, 4096, sms) < heavy, (light, heavy)
    # More rows means more items and never a larger split at the same M.
    assert rf.dense_k_split_makespan(1, 2048, 4096, sms) <= rf.dense_k_split_makespan(1, 256, 4096, sms)
    # A module's roles in one launch: their blocks are one item list.  The
    # GLM KDA input module at TP2 (q, k, v 4096 rows each, b 32, f_a 64,
    # g_a 64: 99 blocks) splits four ways at decode.
    kda_rows, kda_blocks = 3 * 4096 + 32 + 64 + 64, 3 * 32 + 3
    for m in (1, 4, 16, 64, 512):
        got = rf.dense_k_split_makespan(m, kda_rows, 4096, sms, blocks=kda_blocks)
        assert got == restated(m, kda_rows, 4096, blocks=kda_blocks), (m, got)
    assert rf.dense_k_split_makespan(1, kda_rows, 4096, sms, blocks=kda_blocks) == 4


#: GLM-5.3's dense roles as one rank's dense launch sees them (rows x K): the
#: KDA, MLA and indexer projections, the LM head's TP2 vocab cut, the dense MLP
#: and shared expert at TP2, and the whole and TP2 shapes above.
#: ``g_b_proj`` (K = 64) is absent: the launch refuses K < 128.
GLM_DENSE_ROLES = {
    "kda_qkv_o": (4096, 4096), "b_proj": (32, 4096), "f_a_g_a_proj": (64, 4096),
    "f_b_proj": (4096, 128), "q_a_proj": (1536, 4096), "kv_a_proj_with_mqa": (512, 4096),
    "q_b_proj": (8192, 1536), "indexer_wq_b": (4096, 1536), "lm_head_tp2": (77440, 4096),
    "mlp_gate_up_tp2": (6144, 4096), "mlp_down_tp2": (4096, 6144),
    "shared_gate_up_tp2": (1024, 4096), "shared_down_tp2": (4096, 1024),
    "dense_down": (4096, 6144), "dense_gate_up": (12288, 4096), "dense_down_tp2_cut": (4096, 3072),
}


def test_every_split_the_model_picks_keeps_two_chunks_per_item():
    """tessera#805: the producers rewrite an item's descriptor slot two items
    after claiming it, so the split launch is legal only while every item keeps
    two K chunks (``floor(nk / S) >= 2``), and ``dense_k_split`` searches no
    further.  Swept over few-row and small-K roles and three SM counts."""
    for sms in (48, 132, 188):
        for rows in (4, 32, 64, 128, 256, 512, 4096):
            for cols in (128, 160, 256, 512, 1024, 4096):
                cap = rf.dense_split_max(cols)
                assert cap == cols // rf.BK // 2 >= 2
                for m in (1, 2, 3, 6, 16, 64, 65, 200):
                    for tile_words in (None, 16 * cols, 128 * cols):
                        s = rf.dense_k_split(m, rows, cols, sms, fixup=False, tile_words=tile_words)
                        assert 1 <= s <= cap, (sms, rows, cols, m, tile_words, s)
                        assert (cols // rf.BK) // s >= 2
    # where the bound binds: a 128 x 256 role at M = 1 asked for S = 8 (= nk,
    # one chunk per item) before the bound, and takes 4 now
    assert rf.dense_k_split(1, 128, 256, 48, fixup=False) == 4


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_a_split_that_leaves_an_item_one_chunk_is_refused_by_name(family):
    """tessera#805: the library refuses ``k_split > dense_split_max(K)`` by
    name, as the E2M1 launch does, and takes the bound itself."""
    expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    lib = rf._ext(role.library)
    sms = rf._sm_count(torch.cuda.current_device())
    m = 3
    _x, xq, a = _inputs(family, m, COLS, 8051)
    empty = xq.new_empty(0, dtype=torch.float32)
    cap = rf.dense_split_max(COLS)

    def native(s):
        out = torch.empty(m, ROWS, dtype=torch.bfloat16, device="cuda")
        partial = torch.empty((s, m, ROWS), dtype=torch.float32, device="cuda")
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        lib.dense_forward(bool(role.fp8), xq, a if a is not None else empty,
                          role.words, role.table16, role.init, role.has_init, role.wscale,
                          role.runs, role.bdesc, int(role.tile_words), int(role.slot_words), counter, s,
                          partial, out, sms, rf.BM)
        return out

    with pytest.raises(RuntimeError, match="two K chunks"):
        native(cap + 1)
    with pytest.raises(RuntimeError, match="two K chunks"):
        native(COLS // rf.BK)
    _within(native(cap), _bound(expert, family, xq, a, cap), f"{family} M={m} S={cap} (the bound)")




# --- every rate, and the two-rate schedules (tessera#694) -------------------------

@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", Q256_CASES)
def test_dense_forward_decodes_every_rate_exactly(family, q256):
    """One-hot rows through the real kernel: each output element is one
    decoded weight through the epilogue, so the fused output must equal the
    torch restatement of that arithmetic BITWISE at every (row, column) --
    which catches a wrong column map, run offset, or field position at any
    rate, in either run, with and without a start state.  ``S`` is whatever
    the makespan model picks for ``M = cols`` rows, so the split path's
    partials and reduce are read too (a split adds exact zeros only)."""
    _one_hot_exact(family, q256)


@cuda
@pytest.mark.parametrize("family", ["value"], indirect=True)
@pytest.mark.parametrize("q256", VALUE_DENSE_Q256)
def test_dense_forward_decodes_every_value_rate_above_8_exactly(family, q256):
    """The value family's dense launch at every rate 9..14 and every adjacent
    pair 8/9..13/14 (tessera#750 item 4): the lane's decode window spans up to
    five words per 8-row lane group at rates 13 and 14, and the one-hot
    products hold it to the definition bitwise, with and without a start
    state."""
    _one_hot_exact(family, q256, cap=14)


def _one_hot_exact(family, q256, cap=8):
    rates = _sched(COLS, q256, cap)
    assert set(rates) <= set(rf.dense_rates(family)) and len(set(rates)) in (1, 2)
    for seed, init in ((7000 + q256, None), (7100 + q256, _init(COLS, 7200 + q256))):
        expert, bundle = _role(family, rates=rates, seed=seed, init=init)
        assert rf.fused_dense_window_supported(bundle) is None, (family, q256)
        role = rf.prepare_dense_role(bundle)
        assert role.tile_words == 16 * sum(rates) == int(bundle.tile_words)
        _x, xq, a, hot = fb.one_hot_inputs(family, COLS, _quant)
        got = _fused(role, xq, a)
        want = fb.one_hot_expected(expert, family, hot, a)
        bad = (got != want)
        assert not bool(bad.any()), (
            f"{family} q256={q256} rates {sorted(set(rates))} init={init is not None}: "
            f"{int(bad.sum())} of {bad.numel()} one-hot products differ; first at "
            f"{bad.nonzero()[0].tolist()} (column, row)")


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", [768, 832, 928, 1088, 1152, 2048])
@pytest.mark.parametrize("cols", [128, COLS])
def test_dense_forward_at_every_rate_is_within_the_derived_bound(family, q256, cols):
    """Random inputs at the GLM rungs and the extremes, K = 128 (the smallest
    the kernel takes) and 256, M in the split and one-pass regimes: the fused
    output is within ``fused_bound.dense_bound`` of the fp64 reference per
    element, and within twice it of the Triton lane (follow-up 3 of #693:
    the fused-vs-Triton statistic is a pass criterion with a derived limit)."""
    _within_bound(family, q256, cols)


@cuda
@pytest.mark.parametrize("family", ["value"], indirect=True)
@pytest.mark.parametrize("q256", [2176, 2304, 2944, 3456, 3584])
@pytest.mark.parametrize("cols", [128, COLS])
def test_dense_forward_above_rate_8_is_within_the_derived_bound(family, q256, cols):
    """The value family's dense rungs above rate 8 (tessera#750 item 4), from
    the 8/9 pair to rate 14, against the fp64 reference and the Triton lane
    within the same derived bounds as the rungs below 8."""
    _within_bound(family, q256, cols, cap=14)


def _within_bound(family, q256, cols, cap=8):
    rates = _sched(cols, q256, cap)
    expert, bundle = _role(family, cols=cols, rates=rates, seed=7300 + q256 + cols)
    role = rf.prepare_dense_role(bundle)
    sms = rf._sm_count(torch.cuda.current_device())
    w64 = fb.fp64_weight(expert, family)
    for m in (1, 64, 200):
        s = _split(role, m)
        _x, xq, a = _inputs(family, m, cols, 7400 + m + q256)
        a64 = xq.double() * a.double()[:, None] if family == "e4m3" else xq.double()
        r, bound = fb.dense_bound(family, a64, w64, cols, s)
        fused = _fused(role, xq, a)
        what = f"{family} q256={q256} K={cols} M={m} S={s}"
        ratio = fb.check_within(fused, r, bound, f"{what}: fused vs the fp64 reference")
        triton = _triton(bundle, xq, a)
        fb.check_within(triton, r, bound, f"{what}: Triton vs the fp64 reference")
        pair = fb.check_within(fused, triton.double(), bound, f"{what}: fused vs Triton", scale=2.0)
        print(f"RATE-BOUND {what} fused/bound={ratio:.4f} pair/(2*bound)={pair:.4f}")


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_a_row_stride_that_is_only_even_takes_the_unsplit_path(family):
    """Follow-up 4 of #693: the split path's reduce stores four bf16 (uint2)
    at 4-aligned columns, so a ``[M, rows]`` view whose row stride is 2 mod 4
    is refused by the extension for ``k_split > 1`` and ``dense_forward``
    routes it through ``S = 1`` -- same answer as a contiguous output."""
    expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    m = 1
    sms = rf._sm_count(torch.cuda.current_device())
    assert rf.dense_k_split(m, ROWS, COLS, sms, fixup=False, tile_words=role.tile_words) > 1
    _x, xq, a = _inputs(family, m, COLS, 7500)
    wide = torch.zeros(m, ROWS + 2, dtype=torch.bfloat16, device="cuda")
    view = wide[:, :ROWS]
    assert view.stride(0) % 4 == 2
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    rf.dense_forward(role, xq, a, view, counter)
    assert torch.equal(view, _fused(role, xq, a))            # S forced to 1: the one-pass answer
    assert torch.equal(wide[:, ROWS:], torch.zeros_like(wide[:, ROWS:]))
    lib = rf._ext(role.library)
    s = 2
    partial = torch.empty((s, m, ROWS), dtype=torch.float32, device="cuda")
    empty = xq.new_empty(0, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="multiple of 4"):
        lib.dense_forward(bool(role.fp8), xq, a if a is not None else empty,
                          role.words, role.table16, role.init, role.has_init, role.wscale,
                          role.runs, role.bdesc, int(role.tile_words), int(role.slot_words), counter, s,
                          partial, view, sms, rf.BM)


# --- the N-tail: a role whose last 128-row block is partial (tessera#750 WP2) ------

#: Role heights with a partial last block: the quantum itself (4), the GLM KDA
#: input module's small roles at TP2 (``b_proj`` 32, ``f_a_proj``/``g_a_proj``
#: 64), a tail after whole blocks (160 = 128 + 32, 300 = 2 * 128 + 44) and a
#: tail past a 512-row wire tile (548 = 512 + 36).
TAIL_ROWS = [4, 32, 64, 160, 300, 548]


def _sentinel_out(m, rows, *, even_only):
    """A ``[m, rows]`` view into a wider bf16 buffer filled with a sentinel, 8
    columns of it on the left and 8 (or 10) on the right: a row stride that is
    a multiple of 4 lets the split path run, one that is 2 mod 4 forces the
    one-pass path (``dense_forward``)."""
    right = 10 if even_only else 8
    wide = torch.full((m, 8 + rows + right), 7.0, dtype=torch.bfloat16, device="cuda")
    view = wide[:, 8:8 + rows]
    assert (view.stride(0) % 4 == 2) == even_only
    return wide, view


def _untouched(wide, rows):
    return bool((wide[:, :8] == 7).all()) and bool((wide[:, 8 + rows:] == 7).all())


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("rows", TAIL_ROWS)
def test_an_n_tail_role_decodes_exactly_and_stores_only_its_rows(family, rows):
    """One-hot rows through the real kernel at a role height 128 does not
    divide, one run (q256 1024) and two runs (1088), with and without a start
    state, on the split path and the one-pass path: every stored element is
    the definition BITWISE, and not one sentinel column beside the role's
    slice moves -- the partial block's pad rows are decoded and never
    stored."""
    for q256 in (1024, 1088):
        rates = _sched(COLS, q256)
        for init in (None, _init(COLS, 7600 + rows)):
            expert, bundle = _role(family, rows=rows, rates=rates, seed=7700 + rows + q256, init=init)
            assert rf.fused_dense_window_supported(bundle) is None, (family, rows, q256)
            role = rf.prepare_dense_role(bundle)
            _x, xq, a, hot = fb.one_hot_inputs(family, COLS, _quant)
            want = fb.one_hot_expected(expert, family, hot, a)
            m = int(xq.shape[0])
            for even_only in (False, True):
                wide, view = _sentinel_out(m, rows, even_only=even_only)
                rf.dense_forward(role, xq, a, view, torch.zeros(1, dtype=torch.int32, device="cuda"))
                what = (f"{family} rows={rows} q256={q256} init={init is not None} "
                        f"{'one-pass' if even_only else 'split'}")
                bad = view != want
                assert not bool(bad.any()), (
                    f"{what}: {int(bad.sum())} of {bad.numel()} one-hot products differ; first at "
                    f"{bad.nonzero()[0].tolist()}")
                assert _untouched(wide, rows), f"{what}: a store left the role's column slice"


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("rows", [32, 300])
def test_an_n_tail_role_is_within_the_bound_deterministic_and_replays(family, rows):
    """Random inputs at a tail height: within the derived bound of the fp64
    reference and of the Triton lane in the split and one-pass regimes,
    bitwise equal across runs, and a captured forward replays to the eager
    answer."""
    expert, bundle = _role(family, rows=rows, rates=_sched(COLS, 1088), seed=7800 + rows)
    role = rf.prepare_dense_role(bundle)
    sms = rf._sm_count(torch.cuda.current_device())
    one_pass_m = rf.BM * -(-sms // -(-rows // rf.BN))
    assert rf.dense_k_split(one_pass_m, rows, COLS, sms, fixup=False, tile_words=role.tile_words) == 1
    assert rf.dense_k_split(1, rows, COLS, sms, fixup=False, tile_words=role.tile_words) > 1
    for m in (1, 64, 200, one_pass_m):
        _x, xq, a = _inputs(family, m, COLS, 7900 + m + rows)
        fused = _fused(role, xq, a)
        s = _split(role, m)
        _within(fused, _bound(expert, family, xq, a, s), f"{family} rows={rows} M={m} S={s}",
                triton=_triton(bundle, xq, a))
        for _ in range(2):
            assert torch.equal(_fused(role, xq, a), fused), (family, rows, m)
    m = 40
    _x, xq, a = _inputs(family, m, COLS, 31)
    eager = _fused(role, xq, a)
    out = torch.empty_like(eager)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            _fused(role, xq, a, out, counter)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _fused(role, xq, a, out, counter)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_the_kda_input_module_takes_the_fused_lane(family, monkeypatch):
    """The GLM KDA input module at TP2 is q, k, v, b, f_a and g_a (12448 rows
    per rank: 3 x 4096 + 32 + 64 + 64).  Its small roles used to keep the
    whole module on the Triton lane; with the N-tail every role is served by
    the fused identity into its column slice.  Scaled here to K = 256 and
    256-row q/k/v, with the tail roles between and after the whole ones, so a
    stray store from any role lands in a neighbour the bound check reads."""
    from tessera.serving.native_window import LANE_FUSED

    monkeypatch.delenv(rf.ENV_TOGGLE_DENSE, raising=False)
    roles = [("q_proj", 256), ("b_proj", 32), ("k_proj", 256), ("f_a_proj", 64),
             ("v_proj", 256), ("g_a_proj", 64)]
    blob, scheme, ref_w = _encode_module(family, roles, cols=256, seed=13)
    module = _module(blob, scheme)
    assert module.lane == LANE_FUSED and module.lane_reason is None
    rows = sum(r for _, r in roles)
    for m in (1, 5, 64, 129):
        x, xq, a = _inputs(family, m, 256, 800 + m)
        got = _served(module, family, xq, x, a)
        assert got.shape == (m, rows)
        _within(got, _module_bound(family, ref_w, xq, x, a),
                f"{family} KDA-shaped module M={m} vs the materialised reference")


def test_the_run_pair_and_block_descriptor_are_the_packers_layout():
    """Pure host arithmetic: the run pair restates a one- or two-run table and
    refuses three runs, two rates that are not adjacent, a wrong offset or a
    run that does not tile K; the
    block descriptor lists each block's low-rate columns then its high-rate
    columns in ascending position with the running low-rate count -- checked
    against a direct restatement over the packer's permutation."""
    cols = 128
    rates = _sched(cols, 928)                                        # 3/4 mixed, 80 at rate 4
    n_lo = rates.count(3)
    perm = torch.tensor(sorted(range(cols), key=lambda c: (rates[c], c)), dtype=torch.int32)
    runs = torch.tensor([[3, 0, n_lo, 0], [4, n_lo, cols - n_lo, 16 * 3 * n_lo]], dtype=torch.int32)
    pair, why = rf.run_pair(runs, cols)
    assert why is None and pair.tolist() == [3, 0, n_lo, 0, 4, n_lo, cols - n_lo, 48 * n_lo]
    assert rf.pair_tile_words(pair) == 16 * sum(rates)
    one, why = rf.run_pair(torch.tensor([[5, 0, cols, 0]], dtype=torch.int32), cols)
    assert why is None and one.tolist() == [5, 0, cols, 0, 0, cols, 0, 80 * cols]
    assert rf.pair_tile_words(one) == 16 * 5 * cols
    for bad, word in ((torch.tensor([[2, 0, 64, 0], [3, 64, 32, 2048], [4, 96, 32, 3584]]), "3 runs"),
                      (torch.tensor([[3, 0, n_lo, 0], [4, n_lo, cols - n_lo, 0]]), "do not tile"),
                      (torch.tensor([[4, 0, n_lo, 0], [3, n_lo, cols - n_lo, 64 * n_lo]]), "not above"),
                      # a pair no grammar schedule emits: the lane reads adjacent rates only
                      (torch.tensor([[2, 0, 64, 0], [4, 64, 64, 16 * 2 * 64]]), "not adjacent"),
                      (torch.tensor([[9, 0, cols, 0]]), "rate in 1..8"),
                      (torch.tensor([[4, 0, cols - 32, 0]]), "covers")):
        got, why = rf.run_pair(bad.to(torch.int32), cols)
        assert got is None and word in why, (bad.tolist(), why)
    assert rf.perm_reason(perm, n_lo, cols) is None
    swapped = perm.clone()
    swapped[0], swapped[1] = perm[1], perm[0]                        # a descent inside the low run
    assert "ascending" in rf.perm_reason(swapped, n_lo, cols)
    assert "not a permutation" in rf.perm_reason(torch.zeros(cols, dtype=torch.int32), n_lo, cols)
    desc = rf.block_desc(perm, n_lo, cols)
    assert tuple(desc.shape) == (1, cols // 32, rf.BDESC_INTS) and desc.dtype == torch.int32
    is_hi = [rates[c] == 4 for c in range(cols)]
    before = 0
    for kc in range(cols // 32):
        block = list(range(32 * kc, 32 * kc + 32))
        order = [c - 32 * kc for c in block if not is_hi[c]] + [c - 32 * kc for c in block if is_hi[c]]
        words = desc[0, kc].tolist()
        got = [(words[i // 4] >> (8 * (i % 4))) & 0xFF for i in range(32)]
        assert got == order, kc
        cnt_lo = sum(1 for c in block if not is_hi[c])
        assert words[8] == before and words[9] == cnt_lo and words[10] == words[11] == 0
        before += cnt_lo
    assert before == n_lo


# --- the wide superblock (tessera#741) ------------------------------------------

@cuda
@pytest.mark.parametrize("family,q256", [(lib, q) for lib in ("e4m3", "e4m3mma") for q in (1024, 832, 1088, 2048)],
                         indirect=["family"])
def test_wide_dense_superblocks_are_bitwise_the_64_row_launch(family, q256, monkeypatch):
    """The E4M3 dense launch at 128-row superblocks (unsplit) gives the
    64-row launch's bits on both E4M3 libraries at every fill of the last
    superblock -- M below, at and past 64 and 128 -- at the one-run and
    two-run rungs, with and without a row cut's start state.  K is held
    unsplit so both widths run at every M; the oracle parity tests hold the
    64-row launch."""
    monkeypatch.setattr(rf, "dense_k_split", lambda *a, **k: 1)
    for init in (None, _init(COLS, 43)):
        _expert, bundle = _role(family, rates=_sched(COLS, q256), seed=720 + q256, init=init)
        role = rf.prepare_dense_role(bundle)
        for m in (1, 63, 64, 65, 127, 128, 129, 200, 300):
            _x, xq, a = _inputs(family, m, COLS, 90 + m)
            monkeypatch.setenv(rf.ENV_WIDE, "0")
            narrow = _fused(role, xq, a)
            monkeypatch.setenv(rf.ENV_WIDE, "1")
            wide = _fused(role, xq, a)
            assert torch.equal(wide, narrow), (role.library, q256, m, init is not None)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_the_dense_width_follows_the_split_and_the_family(family, monkeypatch):
    """A split launch keeps 64-row superblocks (the split model is the 64-row
    one, and a split has SMs to fill, not rows); an unsplit E4M3 launch takes
    the width ``superblock_rows`` picks, on either instruction; the value
    family has 64 only."""
    _expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    lib = rf._ext(role.library)
    seen = []

    class Spy:
        def __getattr__(self, name):
            return getattr(lib, name)

        def dense_forward(self, *args):
            seen.append((int(args[-5]), int(args[-1])))          # (k_split, bm)
            return lib.dense_forward(*args)

    monkeypatch.setattr(rf, "_ext", lambda _library: Spy())
    sms = rf._sm_count(torch.cuda.current_device())
    one_pass_m = rf.BM * -(-sms // (ROWS // rf.BN))
    monkeypatch.setenv(rf.ENV_WIDE, "1")
    for m in (1, one_pass_m):
        _x, xq, a = _inputs(family, m, COLS, 60 + m)
        seen.clear()
        _fused(role, xq, a)
        (s, bm), = seen
        want = rf.BM_WIDE if (family == "e4m3" and s == 1) else rf.BM
        assert bm == want and (s > 1) == (m == 1), (role.library, m, s, bm)
    monkeypatch.setenv(rf.ENV_WIDE, "0")
    seen.clear()
    _x, xq, a = _inputs(family, one_pass_m, COLS, 61)
    _fused(role, xq, a)
    assert seen == [(1, rf.BM)]


# --- random fractional mixes inside every run table (tessera#750) ----------------

#: The dense twin of ``test_routed_fused_window.test_random_mixes_inside_every_pair_decode_exactly``:
#: every adjacent pair the family's dense identity reads (1/2..7/8 on E4M3,
#: 1/2..13/14 on the value family since contract v51) is attested at random
#: rungs inside it, with the upper-rate columns placed at random.
DENSE_MIX_CASES = [(lib, r) for lib in LIBRARY_IDS
                   for r in rf.dense_rates("e4m3" if lib == "e4m3mma" else lib)
                   if r + 1 in rf.dense_rates("e4m3" if lib == "e4m3mma" else lib)]


def _mix_rungs(r, seed, draws=4):
    """Rungs strictly inside ``(256 r, 256 (r + 1))`` over 256 columns: one
    upper-rate column, all but one, and random interior counts (fixed seed)."""
    import random

    rng = random.Random(seed)
    return [256 * r + 1, 256 * r + 255] + sorted(rng.sample(range(256 * r + 2, 256 * r + 255), draws - 2))


@cuda
@pytest.mark.parametrize("family,r", DENSE_MIX_CASES, indirect=["family"])
def test_dense_random_mixes_inside_every_pair_decode_exactly(family, r):
    """At random rungs of the pair ``(r, r + 1)``, placed at random: one-hot
    rows decode bitwise with and without a start state, random inputs sit
    within the derived bound in the split and one-pass regimes, and the
    forward replays in a CUDA graph.  A pair above rate 8 is scheduled at the
    value family's dense cap, 14; the pairs up to 7/8 keep cap 8, so their
    rungs and placements are the ones v50 attested."""
    from fractions import Fraction

    from tessera.grammar import rate_set

    cap = 8 if r + 1 <= 8 else max(rf.dense_rates(family))
    sms = rf._sm_count(torch.cuda.current_device())
    for q256 in _mix_rungs(r, 7700 + r):
        assert rate_set(Fraction(q256, 256), cap=cap) == (r, r + 1), q256
        g = torch.Generator().manual_seed(7800 + q256)
        sched = _sched(COLS, q256, cap)
        rates = tuple(sched[i] for i in torch.randperm(COLS, generator=g).tolist())
        for seed, init in ((7900 + q256, None), (8000 + q256, _init(COLS, 8100 + q256))):
            expert, bundle = _role(family, rates=rates, seed=seed, init=init)
            assert rf.fused_dense_window_supported(bundle) is None, (family, q256)
            role = rf.prepare_dense_role(bundle)
            assert role.tile_words == 16 * sum(rates)
            _x, xq, a, hot = fb.one_hot_inputs(family, COLS, _quant)
            got = _fused(role, xq, a)
            want = fb.one_hot_expected(expert, family, hot, a)
            bad = got != want
            assert not bool(bad.any()), (
                f"{family} q256={q256} init={init is not None}: {int(bad.sum())} of "
                f"{bad.numel()} one-hot products differ; first at {bad.nonzero()[0].tolist()}")
        w64 = fb.fp64_weight(expert, family)
        one_pass_m = rf.BM * -(-sms // (ROWS // rf.BN))
        for m in (1, one_pass_m):
            s = _split(role, m)
            _x, xq, a = _inputs(family, m, COLS, 8200 + m + q256)
            r64, bound = fb.dense_bound(family, _a64(family, xq, a), w64, COLS, s)
            fb.check_within(_fused(role, xq, a), r64, bound,
                            f"{family} q256={q256} M={m} S={s}: fused vs the fp64 reference")
        _x, xq, a = _inputs(family, 40, COLS, 8300 + q256)
        eager = _fused(role, xq, a)
        out = torch.empty_like(eager)
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _fused(role, xq, a, out, counter)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _fused(role, xq, a, out, counter)
        for _ in range(2):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager), (family, q256)


# --- one launch per module, the split reduced in-kernel (tessera#750 WP2) ----------

#: The E4M3 libraries: their dense launch takes a module's roles and reduces a
#: K split in-kernel (``dense_forward_roles``).  The value library keeps one
#: launch per role and the reduce launch.
E4M3_LIBRARY_IDS = [lib for lib in LIBRARY_IDS if lib != "value"]
#: 512 columns: 16 K chunks, so a fixup split may be 1 .. 5 (``dense_fixup_split_max``),
#: and S = 5 leaves items of three chunks, the fewest the pipeline allows.
WIDE_COLS = 512


def _force_split(monkeypatch, s):
    """Every launch after this runs at ``s`` (``dense_k_split`` is read per call)."""
    monkeypatch.setattr(rf, "dense_k_split", lambda *args, **kw: s)


def _roles_out(roles, xq, a, *, fixup=True):
    out = torch.empty(int(xq.shape[0]), sum(r.rows for r in roles), dtype=torch.bfloat16, device="cuda")
    rf.dense_forward_roles(roles, xq, a, out, fixup=fixup)
    return out


@cuda
@pytest.mark.parametrize("family", E4M3_LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("rows", [256, 160, 32, 12, 4])
def test_the_in_kernel_fixup_is_the_reduce_kernel_bitwise(family, rows, monkeypatch):
    """The same partials reduced two ways -- in the kernel by the last split
    of each tile to arrive, and by ``dense_reduce_kernel`` after the launch --
    agree BITWISE at every split the launch takes (2 .. 5, the last at three K
    chunks per item), at one superblock (M = 1, 40, 64) and several (65, 200),
    for whole blocks and N-tails down to the row quantum (4).  Both sum in
    split order from 0.f, so the arrival order the fixup sees does not reach
    the output."""
    _expert, bundle = _role(family, rows=rows, cols=WIDE_COLS, rates=_sched(WIDE_COLS, 1088),
                            seed=9100 + rows)
    role = rf.prepare_dense_role(bundle)
    assert rf.dense_fixup_split_max(WIDE_COLS) == 5
    for m in (1, 40, 64, 65, 200):
        _x, xq, a = _inputs(family, m, WIDE_COLS, 9200 + m)
        for s in range(2, rf.dense_fixup_split_max(WIDE_COLS) + 1):
            _force_split(monkeypatch, s)
            reduced = _fused(role, xq, a)                     # one role, the reduce launch
            fixed = _roles_out([role], xq, a)                 # the in-kernel fixup
            assert torch.equal(fixed, reduced), (family, rows, m, s)
            assert torch.equal(_roles_out([role], xq, a, fixup=False), reduced)


#: Modules in miniature with role boundaries everywhere: whole blocks, N-tails
#: (32, 64, 160 rows: the KDA input module's small roles and a tail after a
#: whole block), two roles of the same height apart, and roles of 4 and 12
#: rows ahead of others, so a role's first column is 4-aligned but not
#: 32-aligned (the row quantum, ``DENSE_ROW_QUANTUM``).
MODULE_ROWS = [256, 32, 64, 160, 256]
MODULE_ROW_SETS = [MODULE_ROWS, [4, 256, 12, 32, 160]]


@cuda
@pytest.mark.parametrize("family", E4M3_LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("module_rows", MODULE_ROW_SETS, ids=["blocks-and-tails", "quantum-offsets"])
def test_one_launch_of_a_modules_roles_is_each_role_alone_bitwise(family, module_rows, monkeypatch):
    """One launch of five roles against each role launched alone at the same
    split: every role's columns BITWISE equal at its column offset, at S = 1
    (including the wide superblock at M = 200) and in the split regime.  With
    ``test_the_in_kernel_fixup_is_the_reduce_kernel_bitwise`` this ties the
    module launch to the one-role launch the definition-bound tests read."""
    rates = _sched(WIDE_COLS, 832)
    roles = [rf.prepare_dense_role(_role(family, rows=r, cols=WIDE_COLS, rates=rates, seed=9300 + i)[1])
             for i, r in enumerate(module_rows)]
    for m in (1, 40, 200):
        _x, xq, a = _inputs(family, m, WIDE_COLS, 9400 + m)
        for s in (1, 2, rf.dense_fixup_split_max(WIDE_COLS)):
            _force_split(monkeypatch, s)
            together = _roles_out(roles, xq, a)
            offset = 0
            for role in roles:
                alone = _roles_out([role], xq, a)
                assert torch.equal(together[:, offset:offset + role.rows], alone), (family, m, s, role.rows)
                offset += role.rows
    # Past MAX_ROLES the module is launched in groups; the answer does not move.
    many = [rf.prepare_dense_role(_role(family, rows=32, cols=WIDE_COLS, rates=rates, seed=9500 + i)[1])
            for i in range(rf.MAX_ROLES + 1)]
    _x, xq, a = _inputs(family, 1, WIDE_COLS, 9600)
    _force_split(monkeypatch, 3)
    together = _roles_out(many, xq, a)
    for i, role in enumerate(many):
        assert torch.equal(together[:, 32 * i:32 * (i + 1)], _roles_out([role], xq, a))


@cuda
@pytest.mark.parametrize("family", E4M3_LIBRARY_IDS, indirect=True)
def test_the_fixup_serves_a_row_stride_that_is_only_even(family, monkeypatch):
    """The fixup stores through the epilogue's four-byte ``store_seg``, which
    needs only an even row stride, and reads the fp32 workspace, which is
    contiguous.  So unlike the reduce launch (uint2 stores) it keeps its split
    for a ``[M, rows]`` view whose row stride is 2 mod 4, gives the answer of
    a contiguous output, and leaves the columns past the view untouched."""
    rows = 160
    role = rf.prepare_dense_role(_role(family, rows=rows, cols=WIDE_COLS, rates=_sched(WIDE_COLS, 1088),
                                       seed=9650)[1])
    for m in (1, 40):
        _x, xq, a = _inputs(family, m, WIDE_COLS, 9660 + m)
        _force_split(monkeypatch, 3)
        wide = torch.zeros(m, rows + 2, dtype=torch.bfloat16, device="cuda")
        view = wide[:, :rows]
        assert view.stride(0) % 4 == 2
        rf.dense_forward_roles([role], xq, a, view)
        assert torch.equal(view, _roles_out([role], xq, a)), (family, m)
        assert torch.equal(wide[:, rows:], torch.zeros_like(wide[:, rows:]))


@cuda
@pytest.mark.parametrize("family", E4M3_LIBRARY_IDS, indirect=True)
def test_a_module_launch_captures_and_replays_against_eager(family, monkeypatch):
    """The work counter and the arrival counts are zeroed inside the captured
    region and the workspace is a graph-pool allocation, so two replays equal
    the eager module launch bitwise, and new inputs replay to the new answer."""
    rates = _sched(WIDE_COLS, 1088)
    roles = [rf.prepare_dense_role(_role(family, rows=r, cols=WIDE_COLS, rates=rates, seed=9700 + i)[1])
             for i, r in enumerate(MODULE_ROWS)]
    _force_split(monkeypatch, 3)
    m = 40
    _x, xq, a = _inputs(family, m, WIDE_COLS, 9800)
    eager = _roles_out(roles, xq, a)
    out = torch.empty_like(eager)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            rf.dense_forward_roles(roles, xq, a, out)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rf.dense_forward_roles(roles, xq, a, out)
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
    _x2, xq2, a2 = _inputs(family, m, WIDE_COLS, 9801)
    xq.copy_(xq2)
    a.copy_(a2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, _roles_out(roles, xq2, a2))


@cuda
@pytest.mark.parametrize("family", ["e4m3"], indirect=True)
def test_dense_forward_roles_refuses_negative_view_in_second_role(family):
    role = rf.prepare_dense_role(_role(family)[1])
    _, x, scale = _inputs(family, 1, COLS, 2112)
    second = dataclasses.replace(role, wscale=torch._neg_view(role.wscale))
    with pytest.raises(GrammarError, match="wscale.*negative view"):
        _roles_out([role, second], x, scale)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_dense_forward_roles_takes_one_rung_of_one_e4m3_library(family):
    """A launch's roles share the rung (cols, tile_words, slot_words) and the
    library; the value family's roles take ``dense_forward``."""
    _expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    _x, xq, a = _inputs(family, 1, COLS, 9950)
    if family == "value":
        with pytest.raises(ValueError, match="one E4M3 library"):
            _roles_out([role], xq, a)
        return
    other = rf.prepare_dense_role(_role(family, cols=WIDE_COLS, seed=9951)[1])
    with pytest.raises(ValueError, match="share cols"):
        rf.dense_forward_roles([role, other], xq, a,
                               torch.empty(1, 2 * ROWS, dtype=torch.bfloat16, device="cuda"))


# --- a split the kernel reduces keeps every item at least STAGES + 1 chunks ----------------

@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_a_split_that_leaves_an_item_fewer_than_three_chunks_is_refused_by_the_fixup_only(family, monkeypatch):
    """The producers run at most ``STAGES`` K chunks ahead of the consumers,
    so an item of fewer than ``STAGES + 1`` chunks could let them rewrite the
    descriptor and row-scale slot of the item two back while it is still
    read.  The in-kernel fixup (``dense_forward_roles``, the E4M3 libraries)
    refuses such a split by name, from the library and through the Python
    entry alike.  The one-role entry keeps the tessera#805 bound,
    ``dense_split_max`` (two chunks per item), on every library."""
    expert, bundle = _role(family)
    role = rf.prepare_dense_role(bundle)
    lib = rf._ext(role.library)
    assert lib.STAGES == rf.STAGES and rf.dense_fixup_split_max(COLS) == 2
    m = 1
    sms = rf._sm_count(torch.cuda.current_device())
    _x, xq, a = _inputs(family, m, COLS, 9900)
    s = rf.dense_fixup_split_max(COLS) + 1
    assert s <= rf.dense_split_max(COLS)
    empty = xq.new_empty(0, dtype=torch.float32)
    a_or_empty = a if a is not None else empty
    # The one-role entry: every split up to the tessera#805 bound, within the numeric bound.
    for k in (s, rf.dense_split_max(COLS)):
        _force_split(monkeypatch, k)
        _within(_fused(role, xq, a), _bound(expert, family, xq, a, k), f"{family} one-role S={k}")
    if family == "value":
        return
    blocks = -(-ROWS // rf.BN)
    nsb = -(-m // rf.BM)
    partial = torch.empty((s, m, ROWS), dtype=torch.float32, device="cuda")
    out = torch.empty(m, ROWS, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="fewer than 3"):
        lib.dense_forward_roles(True, xq, a_or_empty, [role.words], [role.table16], [role.init],
                                [role.has_init], [role.wscale], [role.runs], [role.bdesc],
                                int(role.tile_words), int(role.slot_words),
                                torch.zeros(1 + blocks * nsb, dtype=torch.int32, device="cuda"), s, partial,
                                out, sms, rf.BM, True)
    _force_split(monkeypatch, s)
    with pytest.raises(RuntimeError, match="fewer than 3"):
        _roles_out([role], xq, a)


@cuda
@pytest.mark.parametrize("k_split", [1, 2], ids=["unsplit", "split"])
@pytest.mark.parametrize("family,two_term",
                         [(lib, False) for lib in LIBRARY_IDS] + [(lib, True) for lib in E4M3_LIBRARY_IDS],
                         indirect=["family"], ids=lambda v: {False: "T1", True: "T2"}.get(v, v))
def test_dense_l2_groups_match_cache_sized_row_batches(family, two_term, k_split, monkeypatch):
    """Compare full launches with fit-path launches at the same split and width."""
    k = 7168
    ns = (132,) if family == "value" else (132, 12)
    quantizer = None if two_term else "native"
    roles = [rf.prepare_dense_role(_role(family, rows=n, cols=k, seed=n, quantizer=quantizer)[1], two_term=two_term)
             for n in ns]
    lib = rf._ext(roles[0].library)
    _force_split(monkeypatch, k_split)
    monkeypatch.setenv(rf.ENV_WIDE, "0")
    logical_rows = rf.BM_T2 if two_term else rf.BM
    cache = torch.cuda.get_device_properties(roles[0].words.device).L2_cache_size
    weight_bytes = rf.BN * roles[0].tile_words * 4 // 512
    row_bytes = k if family == "e4m3" and not two_term else 2 * k
    fit_rows = (cache - weight_bytes) // row_bytes
    batch = min(512, fit_rows)
    assert batch > 0
    overflow = 1 << fit_rows.bit_length()
    group_rows = lib.dense_sb_group_size(overflow, logical_rows, row_bytes, weight_bytes, cache) * logical_rows
    whole_groups = -(-overflow // group_rows) * group_rows

    def forward(x, scale):
        if family == "value":
            return _fused(roles[0], x, None)
        if not two_term:
            return _roles_out(roles, x, scale)
        out = scale.new_empty((x.size(1), sum(ns)), dtype=torch.bfloat16)
        rf.dense_forward_roles_t2(roles, x, scale, out)
        return out

    for m in (batch, overflow, whole_groups, whole_groups + logical_rows):
        nsb = -(-m // logical_rows)
        group = lib.dense_sb_group_size(m, logical_rows, row_bytes, weight_bytes, cache)
        if m * row_bytes + weight_bytes <= cache:
            assert group == nsb
        else:
            assert 0 < group < nsb
            if cache == 24 << 20:
                assert group == (13 if family == "value" else 27)
        x = torch.randn((m, k), generator=torch.Generator().manual_seed(m)).bfloat16().cuda()
        scale = None
        if two_term:
            x, scale = rf.quantize_e4m3_two_term_packed(x, library=roles[0].library)
        elif family == "e4m3":
            x, scale = _quant(x)
            scale = scale.reshape(-1)
        full = forward(x, scale)
        pieces = [forward(part.contiguous(), scale[..., i:i + batch].contiguous() if scale is not None else None)
                  for i, part in zip(range(0, m, batch), x.split(batch, dim=-2))]
        assert torch.equal(full.view(torch.int16), torch.cat(pieces).view(torch.int16)), (m, group, nsb)


def test_unsplit_e2m1_has_no_partial_traffic():
    # GB10, R4 per pair. Both candidates fit one wave. Only S=2 transfers partials.
    assert rf.dense_k_split_bandwidth(64, 6144, 3072, 48, tile_words=64 * 3072,
                                      tile_rows=1024, block_rows=256, split_max=24) == 1


@pytest.mark.parametrize("writer", ["counter", "out", "executed"])
def test_dense_rejects_overlap_before_any_role_writes(monkeypatch, writer):
    calls = []
    lib = types.SimpleNamespace(dense_forward=lambda *a: calls.append(a),
                                dense_forward_roles_t2=lambda *a: calls.append(a))
    monkeypatch.setattr(rf, "_ext", lambda *a, **kw: lib)
    monkeypatch.setattr(rf, "_sm_count", lambda _: 48)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def role():
        return rf.FusedDenseWindowRole("e4m3", 128, 256, torch.ones(256, dtype=torch.int32),
            torch.ones(512, dtype=torch.uint8), torch.zeros(256, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32), torch.ones(128), torch.zeros(8, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32), 16384, 8)

    first, last = role(), role()
    before = last.words.clone()
    with pytest.raises(GrammarError, match=f"{writer} overlaps"):
        if writer == "counter":
            rf.dense_forward(last, torch.zeros(1, 256), torch.ones(1), torch.empty(1, 128), last.words[:1])
        else:
            out = last.wscale.view(torch.bfloat16)[None] if writer == "out" else torch.empty(1, 256)
            counts = last.table16.view(torch.int64)[:4] if writer == "executed" else None
            rf.dense_forward_roles_t2([first, last], torch.zeros(2, 1, 256), torch.ones(2, 1),
                                      out, fixup=False, executed=counts)
    assert torch.equal(last.words, before) and not calls
