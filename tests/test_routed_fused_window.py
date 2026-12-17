"""The fused routed window MoE lane (``tessera.routed_fused``, tessera#640).

Parity against the same per-expert definition the grouped GEMM tests use
(``window_gemm_grouped_support.Expert``: each expert's weights ARE the
definition, routing applied on the host), held per element to bounds derived
from the dtypes and operation counts (``fused_bound``), stage by stage on the
exact input each stage consumes, for both window families, with a
TP row cut (per-expert start state), M = 1 and M past one 64-route
superblock, empty and repeated experts, the route-preserving ``gate_up`` and
the reduced ``down_routes`` stages, the SwiGLU clamp, the top-k = 1
weight-on-input placement; CUDA-graph replay (twice, against eager); two-run
bitwise equality of the deterministic reduction; the support predicate's
refusals by name. The loader uses one native class dispatcher.

The lane is a CUDA kernel JIT-built on first use; every GPU case here runs
as a Flux GPU job inside the pinned serving image (Flux GPU path rendered, not qualified)
(``experiments/routed_fused_tests.sh``).
"""

import dataclasses
import functools
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera import routed_fused as rf                    # noqa: E402
from tessera import window_gemm_grouped as wgg            # noqa: E402
from tessera.errors import GrammarError                   # noqa: E402
from tessera.native_window_moe import (PackedWindowMoeBundles,  # noqa: E402
                                       _silu_and_mul, native_window_moe_from_bundles)

import fused_bound as fb                                   # noqa: E402
from window_gemm_grouped_support import Expert, _quant  # noqa: E402

from routed_fused_window_support import (
    cuda,
    LIBRARY_IDS,
    family,
    Q256_CASES,
    CAPTURE_Q256,
    L,
    HIDDEN,
    INTER,
    EXPERTS,
    TOP_K,
    _init,
    _sched,
    _stacks,
    _uniform_class_metadata,
    _bundles,
    _axis_bundles,
    _fused,
    _legacy,
    _routes,
    _w64,
    _a64,
    _per_route,
    _gate_up_bounds,
    _down_bounds,
    _staged_check,
)


@cuda
@pytest.mark.parametrize("q256", [768, 1024, 1536, 2048])
def test_value_down_applies_row_scale_before_router_weight_without_weight_rounding(q256):
    """A midpoint row scale distinguishes epilogue scaling from a folded weight."""
    hidden, inter = 128, 256
    stacks = _stacks("value", hidden=hidden, inter=inter, experts=1,
                     q256=q256, cut=False)
    row_scale = 1.0 + 2.0 ** -8
    for stack in stacks:
        expert = stack[0]
        expert.values.fill_(1.0)
        expert.unit.table.fill_(1.0)
        expert.scale.fill_(row_scale)
    fused = _fused(_bundles("value", stacks))
    x = torch.eye(inter, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(inter, 1, device="cuda", dtype=torch.int32)
    weights = torch.full((inter, 1), 0.75, device="cuda", dtype=torch.float32)
    output = fused.down_routes(x, ids, weights, route_input=True, round_routes=True)
    expected = torch.full_like(output, 0.75390625)
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16)), (
        f"T16 R{q256}: row scale must apply after the dot and before the router weight; "
        f"got {float(output[0, 0])}, expected 0.75390625")


# --- parity ------------------------------------------------------------------

@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_swiglu_preserves_nan_scale_rows(family):
    fused = _fused(_bundles(family, _stacks(family, experts=1, cut=False)))
    fused.gate.scale_all[0, 0] = float("nan")
    fused.up.scale_all[0, 1] = float("nan")
    ids = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    x, scale = fused._quantized(torch.ones(1, HIDDEN, dtype=torch.bfloat16, device="cuda"), None, 1)
    out = torch.empty(1, INTER, dtype=torch.bfloat16, device="cuda")
    expected = torch.arange(INTER, device="cuda") < 2
    for limit in (0.5, float("inf")):
        routing = fused._routing(ids, torch.ones_like(ids, dtype=torch.float32))
        fused._launch(0, x, scale, routing, a_row_mode=0, mul_weight=False, limit=limit, out=out)
        assert torch.equal(out[0].isnan(), expected), "SwiGLU must preserve both NaN scale rows"


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("t", [1, 7, 71])
def test_fused_forward_matches_the_per_expert_oracle_and_the_compact_adapter(family, t):
    """M = 1 (decode), a short batch, and 71 x 3 = 213 routes so at least one
    expert spans two 64-route superblocks; experts 1 and 3 carry a start
    state.  Both lanes are held stage by stage to the derived bounds of the
    fp64 definition (``_staged_check``); the fused forward is its staged
    composition bitwise, and the two lanes agree within twice the bound."""
    stacks = _stacks(family)
    bundles = _bundles(family, stacks)
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, TOP_K, 900 + t)
    *_stages, out = _staged_check(stacks, bundles, x, ids, rw, family, f"{family} T={t}")
    assert out.shape == (t, HIDDEN) and out.dtype == torch.bfloat16


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_fused_swiglu_clamp_is_the_stock_placement(family):
    stacks = _stacks(family, cut=False)
    bundles = _bundles(family, stacks)
    fused = _fused(bundles)
    x = (torch.randn(24, HIDDEN, device="cuda") * 3).bfloat16()
    ids, rw = _routes(24, TOP_K, 77)
    limit = 0.5
    *_stages, out = _staged_check(stacks, bundles, x, ids, rw, family, f"{family} clamp",
                                  limit=limit)
    # the clamp changes the answer, so a lane that ignored it could not pass
    assert not torch.equal(out, fused(x, ids, rw))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_fused_empty_and_repeated_experts(family):
    """Every route to one expert (the others empty) and a batch whose experts
    are all hit: the device work list is sized by route counts, never by E."""
    stacks = _stacks(family, cut=False)
    bundles = _bundles(family, stacks)
    fused = _fused(bundles)
    x = torch.randn(40, HIDDEN, device="cuda").bfloat16()
    rw = torch.rand(40, TOP_K, device="cuda")
    ids = torch.full((40, TOP_K), 2, dtype=torch.int32, device="cuda")
    _staged_check(stacks, bundles, x, ids, rw, family, f"{family} one expert", compact=False)
    ids = torch.arange(40 * TOP_K, device="cuda", dtype=torch.int32).reshape(40, TOP_K) % EXPERTS
    _staged_check(stacks, bundles, x, ids, rw, family, f"{family} all experts", compact=False)
    empty = fused(x[:0], ids[:0], rw[:0])
    assert empty.shape == (0, HIDDEN) and empty.dtype == torch.bfloat16


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_fused_staged_interfaces_match_the_compact_adapters(family):
    """``gate_up`` (route-preserving) and ``down_routes`` (reduced) are the
    stages the routed pair oracle teacher-forces; each lane's stage sits
    inside the derived bound, so the fused and compact stages agree within
    twice it, and their composition is the forward bitwise
    (``_staged_check``)."""
    stacks = _stacks(family)
    bundles = _bundles(family, stacks)
    fused = _fused(bundles)
    t = 33
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, TOP_K, 5)
    gu, act, down, _out = _staged_check(stacks, bundles, x, ids, rw, family, f"{family} staged")
    assert gu.shape == (t, TOP_K, 2 * INTER) and gu.dtype == torch.bfloat16
    if family == "e4m3":
        aq, a2 = _quant(act)
        pre = fused.down_routes(aq, ids, rw, a_scale=a2, route_input=True,
                                apply_router_weight_on_input=False, round_routes=True)
        assert torch.equal(pre, down), "the prequantized path must be the internal quantizer's"
    with pytest.raises(GrammarError):
        fused.gate_up(x, ids, rw, preserve=False)
    with pytest.raises(GrammarError):
        fused.down_routes(act, ids, rw, round_routes=False)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_fused_weight_on_input_is_the_modular_prepare_placement(family):
    stacks = _stacks(family, cut=False)
    bundles = _bundles(family, stacks)
    fused = _fused(bundles)
    t = 19
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, 1, 11)
    _staged_check(stacks, bundles, x, ids, rw, family, f"{family} weight on input",
                  weight_input=True)
    ids3, rw3 = _routes(t, 3, 12)
    with pytest.raises(GrammarError, match="topk=1"):
        fused(x, ids3, rw3, apply_router_weight_on_input=True)


# --- determinism and graphs ------------------------------------------------------

@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_fused_two_runs_are_bitwise_equal(family):
    """The down reduction is a fixed-order per-token sum over route-sorted
    bf16 rows: no atomics, so two runs of the same forward are one tensor."""
    stacks = _stacks(family)
    fused = _fused(_bundles(family, stacks))
    x = torch.randn(71, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(71, TOP_K, 21)
    first = fused(x, ids, rw)
    for _ in range(3):
        assert torch.equal(fused(x, ids, rw), first)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", CAPTURE_Q256)
def test_fused_forward_captures_and_replays_twice_against_eager(family, q256):
    """The device work counter is zeroed INSIDE the captured region, so a
    replay starts a fresh work list; two replays must equal the eager forward
    on the same (static) inputs -- bitwise, the lane being deterministic.  At
    every rung of ``CAPTURE_Q256``: the run pairs, block descriptors and the
    per-launch slot are launch arguments and device tensors the graph holds,
    so a mixed-rate stack replays exactly like the rate-4 one."""
    stacks = _stacks(family, q256=q256)
    fused = _fused(_bundles(family, stacks))
    rates = set(stacks[0][0].rates) | set(stacks[2][0].rates)
    assert rates <= set(rf.ROUTED_LANE_RATES), (q256, sorted(rates))
    t = 40
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, TOP_K, 31)
    eager = fused(x, ids, rw)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fused(x, ids, rw)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused(x, ids, rw)
    for _ in range(2):
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager)
    # new routing under the same static buffers replays to the new answer
    ids2, rw2 = _routes(t, TOP_K, 32)
    ids.copy_(ids2)
    rw.copy_(rw2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, fused(x, ids2, rw2))


# --- the support predicate and the adapter dispatch ------------------------------

@cuda
def test_support_predicate_refuses_by_name():
    value = _stacks("value", cut=False)
    ok = _bundles("value", value)
    assert rf.fused_routed_window_supported(ok.gate, ok.up, ok.down) is None

    def grouped(experts):
        return wgg.prepare_grouped_window_gemm([e.unit for e in experts], block_m=32, block_n=64,
                                               block_k=64)
    # three rates: three runs per expert; the kernel reads the two bracketing the root
    three = grouped([Expert(INTER, HIDDEN, tuple((2, 3, 4)[c % 3] for c in range(HIDDEN)), 700 + i)
                     for i in range(EXPERTS)])
    reason = rf.fused_routed_window_supported(three, ok.up, ok.down)
    assert reason is not None and "runs" in reason
    # two rates (a permuted column order) ARE read since contract v45 (#694) --
    # but gate and up must share the tile stride the one launch reads
    mixed_rates = tuple(3 if c % 2 else 4 for c in range(HIDDEN))
    mixed = grouped([Expert(INTER, HIDDEN, mixed_rates, 710 + i) for i in range(EXPERTS)])
    reason = rf.fused_routed_window_supported(mixed, ok.up, ok.down)
    assert reason is not None and "tile_words" in reason
    mixed_up = grouped([Expert(INTER, HIDDEN, mixed_rates, 720 + i) for i in range(EXPERTS)])
    assert rf.fused_routed_window_supported(mixed, mixed_up, ok.down) is None
    # ... when the two rates are ADJACENT, the pair bracketing a root that every
    # grammar schedule emits: the kernel is instantiated per (low rate, one
    # or two runs), so a wider pair is refused by name, not decoded
    wide_rates = tuple(2 if c % 2 else 4 for c in range(HIDDEN))
    wide = grouped([Expert(INTER, HIDDEN, wide_rates, 760 + i) for i in range(EXPERTS)])
    wide_up = grouped([Expert(INTER, HIDDEN, wide_rates, 770 + i) for i in range(EXPERTS)])
    reason = rf.fused_routed_window_supported(wide, wide_up, ok.down)
    assert reason is not None and "not adjacent" in reason, reason
    # one rate other than 4 everywhere is one run the kernel reads
    rate2 = grouped([Expert(INTER, HIDDEN, (2,) * HIDDEN, 730 + i) for i in range(EXPERTS)])
    rate2_up = grouped([Expert(INTER, HIDDEN, (2,) * HIDDEN, 740 + i) for i in range(EXPERTS)])
    assert rf.fused_routed_window_supported(rate2, rate2_up, ok.down) is None
    # experts that disagree on their schedule: the kernel reads one run pair per
    # stack.  Half the columns at 3 and half at 5, or half at 2 and half at 6,
    # carry the same words (two runs each), so the wire is [E, W] with two runs
    # per expert and the run tables are what differ.
    three_five = tuple(3 if c % 2 else 5 for c in range(HIDDEN))
    two_six = tuple(2 if c % 2 else 6 for c in range(HIDDEN))
    uneven = grouped([Expert(INTER, HIDDEN, three_five if i % 2 else two_six, 750 + i)
                      for i in range(EXPERTS)])
    reason = rf.fused_routed_window_supported(uneven, ok.up, ok.down)
    assert reason is not None and "disagree on their run tables" in reason
    # geometry: an intermediate size the 64-wide half tile cannot cover
    small = _stacks("value", inter=96, hidden=256, cut=False)
    small_b = _bundles("value", small)
    reason = rf.fused_routed_window_supported(small_b.gate, small_b.up, small_b.down)
    # the down bundle's 96 columns fail the per-bundle column rule (a multiple
    # of 32, at least 128) before the cross-bundle geometry check is reached
    assert reason is not None and "down has 96 columns" in reason
    narrow = _stacks("value", inter=128, hidden=192, cut=False)
    narrow_b = _bundles("value", narrow)
    reason = rf.fused_routed_window_supported(narrow_b.gate, narrow_b.up, narrow_b.down)
    assert reason is not None and "hidden" in reason


def test_support_predicate_refuses_cpu_device():
    class B:
        family = "value"
        device = torch.device("cpu")
        experts = 1
    assert "cpu" in rf.fused_routed_window_supported(B, B, B)


def test_the_word_stage_slot_and_shared_memory_are_the_kernels_layout():
    """The host restates the kernel's shared-memory layout (tessera#694): a
    column's slot is its ``2 * rate`` words, plus the two words the odd-rate
    copies start early by (an odd rate's half is 8-byte aligned at odd half
    indices, and the copies are 16-byte pieces from the aligned pair before
    it); a launch's slot is the larger of its pair's, rounded to a multiple of
    4; the word stages sit after the fixed part (two tables for gate/up, one
    for down/dense) and their size follows the slot -- three stages where
    they fit sm_121's block, two where they do not (the 16-bit gate/up
    launch at the 16-word slot of rates 7 and 8)."""
    assert [rf.slot_words_for_rate(r) for r in rf.RATES] == [4, 4, 8, 8, 12, 12, 16, 16]

    def pair(r_lo, r_hi=0, n_hi=0):
        return torch.tensor([r_lo, 0, 64, 0, r_hi, 64, n_hi, 0], dtype=torch.int32)

    assert [rf.slot_words_for_pair(pair(r)) for r in rf.RATES] == [4, 4, 8, 8, 12, 12, 16, 16]
    assert [rf.slot_words_for_pair(pair(lo, lo + 1, 32)) for lo in range(1, 8)] == [4, 8, 8, 12, 12, 16, 16]
    assert rf.slot_words_for_pair(pair(1, 8, 32)) == 16
    # a pair whose high run is empty is the low rate's slot alone
    assert rf.slot_words_for_pair(pair(3, 8, 0)) == 8
    assert rf.smem_bytes(0, 8) == rf.smem_bytes(1, 8) == 91_600 + 3 * 2 * rf.BK * 8 * 4 == 97_744
    assert rf.smem_bytes(0, 12) == 100_816          # rates 5 and 6: 560 B under sm_121's 101,376
    # three stages of the 16-word slot would take 103,888 B, over sm_121's
    # 101,376: the 16-bit gate/up launch runs rates 7 and 8 at two
    assert rf.SMEM_FIXED[0] + rf.WORD_STAGES * 2 * rf.BK * 16 * 4 == 103_888 > rf.SM121_MAX_DYNAMIC_SMEM
    assert [rf.word_stages(0, sw) for sw in (4, 8, 12, 16)] == [3, 3, 3, 2] == \
        [rf.word_stages(1, sw) for sw in (4, 8, 12, 16)]
    assert rf.smem_bytes(0, 16) == rf.smem_bytes(1, 16) == 91_600 + 2 * 2 * rf.BK * 16 * 4 == 99_792
    assert rf.smem_bytes(2, 16) == 70_928           # the one-table down/dense launch: three stages at every rate
    assert all(rf.word_stages(2, sw) == rf.WORD_STAGES for sw in (4, 8, 12, 16))
    assert all(rf.word_stages(m, 16, mma8=True) == rf.WORD_STAGES for m in (0, 1, 2))
    assert rf.WORD_STAGES_MIN == 2 < rf.WORD_STAGES == 3
    # the fixed parts differ by a table and the gate/up launch's second
    # projection in the descriptor ring: 4 chunks x 12 int32 x 4 B
    assert rf.SMEM_FIXED[0] - rf.SMEM_FIXED[2] == 32_768 + rf.DRING_STAGES * rf.BDESC_INTS * 4
    assert rf.SLOT_WORDS_MAX == rf.slot_words_for_rate(rf.RATE_MAX) == 16


class _SmallerDevice:
    """A built library whose device reports ``have`` bytes of opt-in shared
    memory: the refusal path of a part with less than sm_121's."""

    def __init__(self, lib, have):
        self._lib, self._have = lib, int(have)

    def max_dynamic_smem_bytes(self, _index):
        return self._have

    def __getattr__(self, name):
        return getattr(self._lib, name)


@cuda
def test_support_predicate_admits_the_gate_up_slots_the_device_holds(monkeypatch):
    """Every gate/up slot fits sm_121's opt-in shared memory at its word
    stages -- the 16-word slot of rates 7 and 8 at two -- so a rate-7 stack
    (q256 1792) is admitted on the value library, and the library's own
    layout functions are the host's.  A device that holds less is refused by
    name, the launch and both byte counts in the reason (the compact adapter
    serves it)."""
    lib = rf._ext("value")
    have = int(lib.max_dynamic_smem_bytes(torch.cuda.current_device()))
    for mode, sw in ((0, 12), (0, 16), (2, 16)):
        assert int(lib.smem_bytes(mode, sw)) == rf.smem_bytes(mode, sw)
        assert int(lib.word_stages(mode, sw)) == rf.word_stages(mode, sw)
    # predicate == loader on the target: the rates whose one-rate gate/up slot
    # this device holds are exactly the published column_rates_routed_moe
    admitted = tuple(r for r in rf.RATES
                     if rf.smem_bytes(0, rf._round_up_4(rf.slot_words_for_rate(r))) <= have)
    if have == rf.SM121_MAX_DYNAMIC_SMEM:
        assert admitted == rf.ROUTED_LANE_RATES == rf.RATES
    else:  # another device: the published set is sm_121's, and this test says which device it ran on
        assert admitted, have
    stacks = {q256: _bundles("value", _stacks("value", q256=q256, cut=False)) for q256 in (1792, 1536, 1024)}
    for q256, b in stacks.items():
        slot = rf.slot_words_for_rate(q256 // 256)
        if rf.smem_bytes(0, slot) <= have:
            assert rf.fused_routed_window_supported(b.gate, b.up, b.down) is None, q256
    # a device with the 8-word slot's three stages and no more: rates 5..8
    # refused by name, rate 4 admitted
    small = rf.smem_bytes(0, 8)
    real = rf._ext
    monkeypatch.setattr(rf, "_ext", lambda library, *a, **k: _SmallerDevice(real(library, *a, **k), small))
    for q256, slot in ((1792, 16), (1536, 12)):
        b = stacks[q256]
        reason = rf.fused_routed_window_supported(b.gate, b.up, b.down)
        assert reason is not None and "shared memory" in reason and "gate/up" in reason \
            and str(rf.smem_bytes(0, slot)) in reason and str(small) in reason, reason
    b = stacks[1024]
    assert rf.fused_routed_window_supported(b.gate, b.up, b.down) is None


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_the_routed_launches_stop_at_8_where_the_dense_launch_does_not(family):
    """tessera#750 item 4: every library publishes its routed launches'
    ceiling (``ROUTED_RATE_MAX``, 8) beside its dense launch's (``RATE_MAX``:
    14 on the value library, 8 on the E4M3 ones) and the dense slot it sizes.
    A value stack at rate 9, or on the 8/9 pair, is refused by name and keeps
    the compact adapter; the same rates on a dense role take the dense launch
    (``test_dense_fused_window.py``)."""
    library = rf.library_for(family)
    lib = rf._ext(library)
    dense_max = rf.DENSE_RATE_MAX["value" if library == "value" else "e4m3"]
    assert int(lib.ROUTED_RATE_MAX) == rf.RATE_MAX == 8
    assert int(lib.RATE_MAX) == dense_max
    assert int(lib.SLOT_WORDS_MAX) == rf.slot_words_for_rate(dense_max) == (28 if library == "value" else 16)
    if family != "value":
        return
    for q256, why in ((2304, "first run (9, 0, "), (2176, "second run rate 9 is not above the first's 8 within 1..8")):
        b = _bundles("value", _stacks("value", q256=q256, cut=False, cap=14))
        reason = rf.fused_routed_window_supported(b.gate, b.up, b.down)
        assert reason is not None and why in reason, (q256, reason)
        assert "1..8" in reason, reason
        for part, rows, cols in (("gate", INTER, HIDDEN), ("down", HIDDEN, INTER)):
            refusal = rf.fused_routed_unit_shape_refusal(
                "value", part, rows=rows, cols=cols, rates=_sched(cols, q256, 14),
                window_bits=rf.WINDOW_BITS)
            assert refusal is not None and "1..8" in refusal, (q256, part, refusal)




def test_the_published_lane_predicate_is_the_kernels_shape():
    """``ext.ROUTED_FUSED_LANE_REQUIRES`` and the load-time predicate read one
    kernel: every rate 1..8 (contract v45), window bits 14, and the two module
    names are the loader's literals."""
    from tessera.serving import ext

    assert ext.ROUTED_FUSED_LANE_REQUIRES["column_rates"] == list(rf.RATES) == list(range(1, 9))
    # the value library's dense launch reads every rate its 14-bit window holds
    # (tessera#750 item 4); its routed launches keep 1..8, and nothing else in
    # its predicate differs from the E4M3 library's
    assert ext.ROUTED_FUSED_VALUE_LANE_REQUIRES["column_rates"] == list(rf.dense_rates("value")) \
        == list(range(1, 15))
    assert ext.ROUTED_FUSED_VALUE_LANE_REQUIRES["column_rates_routed_moe"] == list(rf.ROUTED_LANE_RATES)
    assert {k: v for k, v in ext.ROUTED_FUSED_VALUE_LANE_REQUIRES.items() if k != "column_rates"} \
        == {k: v for k, v in ext.ROUTED_FUSED_LANE_REQUIRES.items() if k != "column_rates"}
    lanes = {e["module_name_prefix"]: e["lane"] for e in ext.NATIVE_EXTENSIONS if "lane" in e}
    assert lanes[rf.MODULE_NAME_VALUE]["requires"] is ext.ROUTED_FUSED_VALUE_LANE_REQUIRES
    assert lanes[rf.MODULE_NAME_E4M3]["requires"] is ext.ROUTED_FUSED_LANE_REQUIRES
    # the geometry behind the split: the one-table dense launch holds the
    # rate-14 slot (28 words) at three word stages; the two-table gate/up
    # launch cannot hold rate 9's 20-word slot even at two
    assert all(rf.word_stages(2, rf._round_up_4(rf.slot_words_for_rate(r))) == rf.WORD_STAGES
               for r in rf.dense_rates("value"))
    assert rf.smem_bytes(2, rf.slot_words_for_rate(14)) == 80_144 <= rf.SM121_MAX_DYNAMIC_SMEM
    assert rf.slot_words_for_rate(9) == 20
    assert rf.smem_bytes(0, 20) == 91_600 + 2 * 2 * rf.BK * 20 * 4 == 101_840 > rf.SM121_MAX_DYNAMIC_SMEM
    # the routed-expert launch's set is DERIVED from the kernel's shared-memory
    # layout at the target's opt-in limit, and published equal to it
    assert ext.ROUTED_FUSED_LANE_REQUIRES["column_rates_routed_moe"] == list(rf.ROUTED_LANE_RATES) \
        == list(range(1, 9))
    assert rf.ROUTED_LANE_RATES == tuple(
        r for r in rf.RATES
        if rf.smem_bytes(0, rf.slot_words_for_pair(torch.tensor([r, 0, 64, 0, 0, 64, 0, 0], dtype=torch.int32)))
        <= rf.SM121_MAX_DYNAMIC_SMEM)
    assert all(rf.smem_bytes(2, rf.slot_words_for_rate(r)) <= rf.SM121_MAX_DYNAMIC_SMEM for r in rf.RATES)
    assert ext.ROUTED_FUSED_LANE_REQUIRES["window_bits"] == [rf.WINDOW_BITS]
    assert "start_state" not in ext.ROUTED_FUSED_LANE_REQUIRES   # reads a cut and a whole alike
    assert ext.ROUTED_FUSED_E4M3_MODULE_NAME == rf.MODULE_NAME_E4M3
    assert ext.ROUTED_FUSED_VALUE_MODULE_NAME == rf.MODULE_NAME_VALUE
    assert ext.ROUTED_FUSED_SOURCE == rf.SOURCE
    source = (Path(__file__).resolve().parents[1] / "src" / "tessera" / "routed_fused.py").read_text()
    assert 'name="tessera_routed_fused_e4m3"' in source
    assert 'name="tessera_routed_fused_value"' in source
    prefixes = {e["module_name_prefix"] for e in ext.NATIVE_EXTENSIONS}
    assert {rf.MODULE_NAME_E4M3, rf.MODULE_NAME_VALUE} <= prefixes


# --- every rung's schedule: one-hot decode oracle, derived bounds (tessera#694) ----

@cuda
@pytest.mark.parametrize("family", ["value", "e4m3"])
@pytest.mark.parametrize("q256", Q256_CASES)
def test_the_loader_axis_stores_the_start_state_the_kernels_read(family, q256):
    """The serving loader's ``WindowUnitAxis`` stack and the per-unit
    ``prepare_grouped_window_gemm`` stack are one kernel input: both kernels
    (the fused lane's ``init[p]`` and the grouped GEMM's ``init_all[e, kglob]``)
    read the start state at the REPACKED column, so the axis must hold
    ``permuted_start_state()``, not the unit's original-order state.  On a
    mixed-rate rung the repack permutes columns, and an original-order state
    corrupts every row of a TP row cut whose window still holds pre-cut bits:
    rows t with (t + 1) * rate < L, i.e. ceil(L / rate) - 1 of them
    (tessera#729)."""
    stacks = _stacks(family, q256=q256)
    ref, axis = _bundles(family, stacks), _axis_bundles(family, stacks)
    for name in ("gate", "up", "down"):
        a, b = getattr(ref, name), getattr(axis, name)
        assert torch.equal(a.perm_all, b.perm_all), f"q256={q256} {name}: perm differs"
        assert torch.equal(a.has_init, b.has_init), f"q256={q256} {name}: has_init differs"
        bad = a.init_all != b.init_all
        assert not bool(bad.any()), (
            f"{family} q256={q256} {name}: the axis start state differs from the prepared "
            f"stack's in {int(bad.sum())} of {bad.numel()} (expert, repacked column) entries")


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", Q256_CASES)
@pytest.mark.parametrize("build", ["prepare", "axis"])
def test_fused_stages_decode_every_rate_exactly(family, q256, build):
    """One-hot rows through the real kernel, both launches: each output
    element is one decoded weight through the family's epilogue, so
    ``gate_up`` (both halves, two run tables and two block descriptors per
    item) and ``down_routes`` (top_k = 1: the one-route sum is the route) must
    equal the torch restatement of that arithmetic BITWISE for every (expert,
    column, row) -- a wrong column map, run offset or field position at any
    rate, in either run, with or without a start state, shows here.  ``axis``
    builds the stack the way the serving loader does (``_axis_bundles``).  On
    the E4M3 instruction it is also the operand-layout oracle: a byte of the
    B or A tile in the wrong k or n slot of a fragment moves a one-hot
    product to another output element."""
    _decode_exact(family, q256, build)


def _decode_exact(family, q256, build, *, place=None):
    stacks = _stacks(family, q256=q256, place=place)
    gate, up, down = stacks
    assert set(gate[0].rates) <= set(rf.RATES) and len(set(gate[0].rates)) in (1, 2)
    fused = _fused((_bundles if build == "prepare" else _axis_bundles)(family, stacks))
    assert fused.classes[0].tile_words_gate_up == 16 * sum(gate[0].rates)
    assert fused.classes[0].tile_words_down == 16 * sum(down[0].rates)
    _one_hot_exact(fused, stacks, family, f"q256={q256}", EXPERTS)


def _one_hot_exact(fused, stacks, family, tag, experts, *, hidden=HIDDEN, inter=INTER):
    """Both launches on one-hot inputs against ``fb.one_hot_expected`` of
    each role's ground truth (``gate``/``up`` ``[inter, hidden]``, ``down``
    ``[hidden, inter]``), bitwise.  A role is anything with the fields
    ``fused_bound.decoded_weight`` reads."""
    gate, up, down = stacks
    # gate/up: hidden one-hot tokens, every one routed to every expert
    _x, xq, a, hot = fb.one_hot_inputs(family, hidden, _quant)
    ids = torch.arange(experts, device="cuda", dtype=torch.int32).expand(hidden, experts).contiguous()
    rw = torch.ones(hidden, experts, device="cuda")
    gu = fused.gate_up(xq, ids, rw, a_scale=a, preserve=True)
    assert gu.shape == (hidden, experts, 2 * inter)
    for e in range(experts):
        for name, stack, half in (("gate", gate, gu[:, e, :inter]), ("up", up, gu[:, e, inter:])):
            want = fb.one_hot_expected(stack[e], family, hot, a)
            bad = half != want
            assert not bool(bad.any()), (
                f"{family} {tag} {name} expert {e}: {int(bad.sum())} of {bad.numel()} "
                f"one-hot products differ; first at {bad.nonzero()[0].tolist()} (column, row)")
    # down: inter one-hot routes per expert, top_k = 1, unit weight
    _x, xq, a, hot = fb.one_hot_inputs(family, inter, _quant)
    xq_all = xq.repeat(experts, 1).contiguous()
    a_all = a.repeat(experts).contiguous() if a is not None else None
    ids = torch.arange(experts, device="cuda", dtype=torch.int32).repeat_interleave(inter).reshape(-1, 1)
    rw = torch.ones(experts * inter, 1, device="cuda")
    out = fused.down_routes(xq_all, ids, rw, a_scale=a_all, route_input=True, round_routes=True)
    assert out.shape == (experts * inter, hidden)
    for e in range(experts):
        want = fb.one_hot_expected(down[e], family, hot, a)
        got = out[e * inter:(e + 1) * inter]
        bad = got != want
        assert not bool(bad.any()), (
            f"{family} {tag} down expert {e}: {int(bad.sum())} of {bad.numel()} one-hot "
            f"products differ; first at {bad.nonzero()[0].tolist()} (column, row)")


# --- TP2 rank 1 from real encoded bytes, cut by the serving loader (tessera#729) --

#: Experts per rank-1 stack: two distinct encodes per role, so an expert
#: index error cannot hide behind identical units.
TP2_EXPERTS = 2
#: Rank 1's intermediate width.  The parent is ``2 * TP2_INTER`` wide, so the
#: gate/up row cut starts at row 768, inside the second 512-row tile, and the
#: down column cut at column 768, a multiple of the 256-column period a
#: two-rate unit's schedule repeats on (the loader refuses a column cut off
#: that period by name; GLM-5.3's TP2 cut, 1024 of 2048, is on it).
TP2_INTER = 768


@functools.lru_cache(maxsize=None)
def _tp2_rank1_role(grid_family, rows, cols, q256, seed, axis):
    """One role's TP2 rank-1 shard as the routed intake builds it, and its
    ground truth from the WHOLE unit.

    The weight is encoded at ``q256`` on the family's grid (real wire bytes,
    the encoder's own rate placement), the shard plan is
    ``serving.sharding.plan_shard``'s, and the unit is
    ``compact_prep.prepare_window_compact``'s cut -- the loader path whose
    start state tessera#729 corrupted.  ``axis="row"`` is the column-parallel
    gate/up cut: rank 1 starts mid-stream (and mid-tile at row 768), so its
    first ``ceil(L / rate) - 1`` rows decode through the cut's
    ``initial_state``.  ``axis="column"`` is the row-parallel down cut.

    The truth is independent of the cut: the definition's states
    (``reference_states``) over the whole unit's body from the reference
    reader, restricted to rank 1's rows or columns, with the whole unit's
    table (or E4M3 code map) and row scale.  ``grid_family`` is ``value`` or
    ``e4m3``; the two E4M3 instructions share one encode.
    """
    from types import SimpleNamespace

    from tessera.alphabet import BF16_GRID, E4M3_GRID
    from tessera.compact_prep import prepare_window_compact
    from tessera.unit_artifact import parse_compact_wire
    from tessera.export import encode_linear_planes
    from tessera.kernel_window_gemv import reference_states
    from tessera.serving.sharding import AXIS_ROWS, plan_shard
    from tessera.unit_artifact import parse_unit_artifact

    torch.manual_seed(seed)
    weight = (torch.randn(rows, cols, device="cuda") * 0.02).contiguous()
    grid = BF16_GRID if grid_family == "value" else E4M3_GRID
    exported, _unit, _forests = encode_linear_planes(
        weight, grid=grid, q256=q256, name="tp2-rank1", verify=False)
    blob = exported.blob
    if axis == "row":
        plan = plan_shard("m", roles=[("w", rows)], columns=cols, out_partitions=[rows // 2],
                          in_size=cols, tp_rank=1, tp_size=2, input_size=cols, output_size=rows)
    else:
        plan = plan_shard("m", roles=[("w", rows)], columns=cols, out_partitions=[rows],
                          in_size=cols // 2, tp_rank=1, tp_size=2, input_size=cols,
                          output_size=rows)
    lo, hi = int(plan.roles[0].lo), int(plan.roles[0].hi)
    by_rows = plan.axis == AXIS_ROWS
    assert by_rows == (axis == "row") and (lo, hi) != (0, rows if by_rows else cols)
    wire = parse_compact_wire(blob, device="cuda", name="w")
    cut = prepare_window_compact(wire, device="cuda", family=grid_family,
                                 **({"rows": (lo, hi)} if by_rows else {"cols": (lo, hi)}))
    whole = prepare_window_compact(wire, device="cuda", family=grid_family)
    parsed = parse_unit_artifact(blob, device="cuda")
    assert int(parsed.unit.window_bits) == L == rf.WINDOW_BITS
    rates = tuple(int(r) for r in parsed.unit.rates)
    states = reference_states(parsed.unit.body_bits.detach().cpu(), rates, L)
    if by_rows:
        # the cut really inherits history, at the parent's row
        assert int(cut.row_offset) == lo and bool(cut.initial_state.any()), (q256, axis)
        truth = SimpleNamespace(states=states[lo:hi], values=whole.table,
                                scale=whole.scale[lo:hi], unit=whole)
    else:
        assert not bool(cut.initial_state.any()), (q256, axis)
        truth = SimpleNamespace(states=states[:, lo:hi], values=whole.table,
                                scale=whole.scale, unit=whole)
        rates = rates[lo:hi]
    return cut, truth, rates


def _tp2_rank1_stacks(grid_family, q256):
    """``(units, truths)``: gate, up (rank 1's rows of ``[2 * TP2_INTER,
    HIDDEN]``) and down (rank 1's columns of ``[HIDDEN, 2 * TP2_INTER]``) per
    expert, each from its own encode."""
    roles = [[_tp2_rank1_role(grid_family, *shape, q256, 7000 + 10 * e + i, axis)
              for e in range(TP2_EXPERTS)]
             for i, (shape, axis) in enumerate((((2 * TP2_INTER, HIDDEN), "row"),
                                                ((2 * TP2_INTER, HIDDEN), "row"),
                                                ((HIDDEN, 2 * TP2_INTER), "column")))]
    units = tuple([r[0] for r in stack] for stack in roles)
    truths = tuple([r[1] for r in stack] for stack in roles)
    rates = tuple(r[2] for r in (roles[0][0], roles[2][0]))
    return units, truths, rates


def _tp2_rank1_bundles(family, units, build):
    """The rank-1 units through ``prepare_grouped_window_gemm`` (each unit's
    own ``initial_state``) or through the serving loader's
    ``WindowUnitAxis`` (``moe_route._RankLocalPackedIntake``'s path)."""
    from tessera.native_window_moe import WindowUnitAxis

    if build == "prepare":
        gate, up, down = (wgg.prepare_grouped_window_gemm(stack, block_m=32, block_n=64,
                                                          block_k=64)
                          for stack in units)
        return PackedWindowMoeBundles(gate=gate, up=up, down=down, family=family, expert_classes=_uniform_class_metadata(gate))
    parts = {"gate": ("w13", "gate_proj"), "up": ("w13", "up_proj"), "down": ("w2", "down_proj")}
    axes = {"w13": WindowUnitAxis(TP2_EXPERTS, ("gate_proj", "up_proj"), family=family),
            "w2": WindowUnitAxis(TP2_EXPERTS, ("down_proj",), family=family)}
    for name, stack in zip(("gate", "up", "down"), units):
        group, part = parts[name]
        for e, unit in enumerate(stack):
            axes[group].put(part, e, unit)
    soa = {g: axes[g].finish() for g in axes}

    def bundle(name):
        group, part = parts[name]
        slot = soa[group][part]
        return wgg.prepare_grouped_window_gemm_from_soa(words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"],
        native_all=slot["native"], scale_all=slot["scale"], runs_all=slot["runs"],
        init_all=slot["init"], has_init=slot["has_init"], word_off=slot["word_off"],
        tile_words=slot["tile_words"], total_words=slot["total_words"],
        run_off=slot["run_off"], perm_all=slot["perm"], rows=slot["rows"],
        cols=slot["cols"], experts=TP2_EXPERTS, window_bits=slot["window_bits"],
        family=family, block_m=32, block_n=64, block_k=64)

    return PackedWindowMoeBundles(gate=(g := bundle("gate")), up=bundle("up"), down=bundle("down"), family=family, expert_classes=_uniform_class_metadata(g))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", Q256_CASES)
@pytest.mark.parametrize("build", ["prepare", "axis"])
def test_tp2_rank1_cut_through_the_fused_lane_is_the_whole_units_rows(family, q256, build):
    """TP2 rank 1, explicitly, at every rung the routed lane reaches: real
    encoded wires cut by the serving loader, stacked both ways, through both
    fused launches, must reproduce the WHOLE unit's rank-1 rows (gate/up) and
    columns (down) bitwise on one-hot inputs.  This closes the tessera#729
    class end to end -- the synthetic-state tests above hold the kernel to
    whatever start state it is handed; this one holds the handed state to the
    parent stream, so a cut state computed or stored in the wrong column order
    (or at the wrong row) fails in the first ``ceil(L / rate) - 1`` rows of
    every mixed-rate rung."""
    units, truths, (gate_rates, down_rates) = _tp2_rank1_stacks(family, q256)
    mixed = len(set(gate_rates)) > 1
    assert set(gate_rates) | set(down_rates) <= set(rf.RATES)
    if mixed:
        # the repack permutes columns: the #729 condition is live
        perm = units[0][0].rep.perm.cpu()
        assert not torch.equal(perm, torch.arange(perm.numel(), dtype=perm.dtype)), q256
    fused = _fused(_tp2_rank1_bundles(family, units, build))
    _one_hot_exact(fused, truths, family, f"q256={q256} tp2-rank1 {build}", TP2_EXPERTS,
                   inter=TP2_INTER)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", Q256_CASES)
def test_fused_stages_at_every_rate_are_within_the_derived_bounds(family, q256):
    """Random tokens at the rung's schedule: ``gate_up`` is within
    ``fused_bound.dense_bound`` (S = 1) of the fp64 reference per route and
    element; ``down_routes`` on the SAME quantised intermediate is within the
    per-route bound (one more multiply, the routing weight) summed by
    ``route_sum_bound``; and the forward IS the composition of the two stages
    through the host SwiGLU, bitwise (the kernel's fused epilogue rounds gate
    and up to bf16, widens, clamps and activates in fp32 as ``_silu_and_mul``
    does), so the end-to-end forward is held by the stage bounds without a
    limit of its own.  Both lanes sit inside the bound, so the compact adapter
    is within twice it of the fused lane."""
    _rate_bound(family, q256)


def _rate_bound(family, q256, *, place=None):
    stacks = _stacks(family, q256=q256, place=place)
    gate, up, down = stacks
    bundles = _bundles(family, stacks)
    fused, legacy = _fused(bundles), _legacy(bundles)
    t = 71
    x = torch.randn(t, HIDDEN, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(8000 + q256)).bfloat16()
    ids, rw = _routes(t, TOP_K, 8100 + q256)
    # stage 1
    a64 = _a64(family, x)
    refs, bounds = zip(*(fb.dense_bound(family, a64, w, HIDDEN, 1) for w in _w64(gate, family)))
    r_g, b_g = _per_route(torch.stack(refs), ids), _per_route(torch.stack(bounds), ids)
    refs, bounds = zip(*(fb.dense_bound(family, a64, w, HIDDEN, 1) for w in _w64(up, family)))
    r_u, b_u = _per_route(torch.stack(refs), ids), _per_route(torch.stack(bounds), ids)
    gu = fused.gate_up(x, ids, rw, preserve=True)
    what = f"{family} q256={q256}"
    fb.check_within(gu[..., :INTER], r_g, b_g, f"{what}: gate vs the fp64 reference")
    fb.check_within(gu[..., INTER:], r_u, b_u, f"{what}: up vs the fp64 reference")
    g_l = legacy.gate(x, ids, rw, preserve=True, apply_router_weight_on_input=False)
    u_l = legacy.up(x, ids, rw, preserve=True, apply_router_weight_on_input=False)
    fb.check_within(gu[..., :INTER], g_l.double(), b_g, f"{what}: gate fused vs compact", scale=2.0)
    fb.check_within(gu[..., INTER:], u_l.double(), b_u, f"{what}: up fused vs compact", scale=2.0)
    # stage 2 on the same intermediate
    act = _silu_and_mul(gu[..., :INTER].reshape(t * TOP_K, INTER),
                        gu[..., INTER:].reshape(t * TOP_K, INTER), clamp_limit=None)
    h64 = _a64(family, act)                                                # [T*K, I]
    rw64 = rw.double().reshape(t * TOP_K, 1)
    refs, bounds = zip(*(fb.dense_bound(family, h64, w, INTER, 1, weight=rw64)
                         for w in _w64(down, family)))
    flat_ids = ids.reshape(-1, 1)
    r_d = _per_route(torch.stack(refs), flat_ids).reshape(t, TOP_K, HIDDEN)
    b_d = _per_route(torch.stack(bounds), flat_ids).reshape(t, TOP_K, HIDDEN)
    # each route is rounded to bf16 before the sum: its bound already ends in
    # half a bf16 ulp; the token sum adds gamma(top_k) and one more rounding
    r_tok, b_tok = fb.route_sum_bound(r_d, b_d, top_k_dim=1)
    dn = fused.down_routes(act, ids, rw, route_input=True, round_routes=True)
    ratio = fb.check_within(dn, r_tok, b_tok, f"{what}: down vs the fp64 reference")
    dn_l = legacy.down(act, ids, rw, route_input=True, apply_router_weight_on_input=False,
                       round_routes=True)
    fb.check_within(dn, dn_l.double(), b_tok, f"{what}: down fused vs compact", scale=2.0)
    # the forward is the composition, bitwise
    out = fused(x, ids, rw)
    diff = int((out != dn).sum())
    assert diff == 0, f"{what}: the forward differs from its staged composition in {diff} elements"
    print(f"ROUTED-RATE-BOUND {what} down/bound={ratio:.4f}")


# --- the E4M3 instruction (``tessera_routed_fused_mma_e4m3``) ---------------------

#: The rungs at the 16-word gate/up slot: q256 1792 is rate 7, 1920 the 7/8
#: pair, 2048 rate 8.  The E4M3 instruction's 16 KB byte tables hold three
#: word stages of it (58,832 B against sm_121's 101,376 B); the 16-bit
#: libraries' 32 KB tables hold two (99,792 B; three would be 103,888 B).
SLOT16_Q256 = [1792, 1920, 2048]


def test_library_for_reads_the_instruction_choice(monkeypatch):
    monkeypatch.delenv(rf.ENV_E4M3_MMA, raising=False)
    assert rf.library_for("e4m3") == "e4m3mma" and rf.library_for("value") == "value"
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "f16")
    assert rf.library_for("e4m3") == "e4m3"
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3")
    assert rf.library_for("e4m3") == "e4m3mma" and rf.library_for("value") == "value"
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "fp8")
    with pytest.raises(GrammarError, match=rf.ENV_E4M3_MMA):
        rf.library_for("e4m3")
    assert rf.library_for("value") == "value"      # the value family has one library


def test_the_e4m3_instructions_layout_and_rates():
    """The E4M3 instruction's library halves the table and operand-tile bytes:
    two 16 KB tables for gate/up where the 16-bit libraries hold 32 KB, and
    8-bit A and B stages.  Its gate/up launch therefore fits every rate, and
    the published ``column_rates_routed_moe`` of its extension entry is
    derived from that layout like the 16-bit entries' is."""
    from tessera.serving import ext

    # one byte less per table entry and per operand element: 16 KB per table,
    # and the two operand stages' B (BK x BN) and A (BM x BK) tiles
    stages = 2 * (rf.BK * rf.BN + rf.BM * rf.BK)
    # ... and it alone stages each half's stream history word (768 B)
    assert rf.PREV_REGION_BYTES_MMA8 == 3 * 2 * rf.BK * 4 == 768
    # ... and, with the default-off activation ring (MMA8_A_RING), its raw tiles
    ring = rf.A_RING_BYTES_MMA8
    assert rf.SMEM_FIXED[0] - rf.SMEM_FIXED_MMA8[0] == 2 * 16_384 + stages - rf.PREV_REGION_BYTES_MMA8 - ring
    assert rf.SMEM_FIXED[2] - rf.SMEM_FIXED_MMA8[2] == 16_384 + stages - rf.PREV_REGION_BYTES_MMA8 - ring
    assert rf.smem_bytes(0, 16, mma8=True) == 59_600 + ring <= rf.SM121_MAX_DYNAMIC_SMEM
    assert rf.routed_lane_rates("e4m3mma") == rf.RATES
    assert rf.routed_lane_rates("e4m3") == rf.routed_lane_rates("value") == rf.ROUTED_LANE_RATES
    assert ext.ROUTED_FUSED_MMA_E4M3_LANE_REQUIRES["column_rates_routed_moe"] \
        == list(rf.routed_lane_rates("e4m3mma"))
    assert {k: v for k, v in ext.ROUTED_FUSED_MMA_E4M3_LANE_REQUIRES.items()
            if k != "column_rates_routed_moe"} == {k: v for k, v in ext.ROUTED_FUSED_LANE_REQUIRES.items()
                                                   if k != "column_rates_routed_moe"}
    assert ext.ROUTED_FUSED_MMA_E4M3_MODULE_NAME == rf.MODULE_NAME_E4M3MMA
    source = (Path(__file__).resolve().parents[1] / "src" / "tessera" / "routed_fused.py").read_text()
    assert 'name="tessera_routed_fused_mma_e4m3"' in source
    # no other entry's glob matches this library's file, nor this one's theirs
    import fnmatch
    entries = {e["module_name_prefix"]: e["filename_glob"] for e in ext.NATIVE_EXTENSIONS}
    for name in entries:
        hits = [p for p, g in entries.items() if fnmatch.fnmatch(f"{name}.so", g)]
        assert hits == [name], (name, hits)


@cuda
@pytest.mark.parametrize("q256", SLOT16_Q256)
def test_every_library_serves_gate_up_at_rates_7_and_8(q256, monkeypatch):
    """Every library admits the 16-word gate/up slot: the 16-bit ones at two
    word stages, the E4M3 instruction's at three, each as its own layout
    says.  The one-hot oracle, the derived bounds and graph replay at these
    rungs are ``Q256_CASES`` / ``CAPTURE_Q256`` on every library."""
    for library, family, choice in (("value", "value", None), ("e4m3", "e4m3", "f16"),
                                    ("e4m3mma", "e4m3", "e4m3")):
        if choice is not None:
            monkeypatch.setenv(rf.ENV_E4M3_MMA, choice)
        b = _bundles(family, _stacks(family, q256=q256, cut=False))
        assert rf.fused_routed_window_supported(b.gate, b.up, b.down) is None, library
        fused = _fused(b)
        assert fused.library == library
        mma8 = rf.library_mma8(library)
        lib = rf._ext(library)
        stages = int(lib.word_stages(0, fused.classes[0].slot_words_gate_up))
        assert stages == rf.word_stages(0, fused.classes[0].slot_words_gate_up, mma8=mma8) \
            == (rf.WORD_STAGES if mma8 else rf.WORD_STAGES_MIN), library
        assert int(lib.launch_smem_bytes(0, fused.classes[0].slot_words_gate_up, rf.BM)) \
            == rf.launch_smem_bytes(0, fused.classes[0].slot_words_gate_up, mma8=mma8) <= rf.SM121_MAX_DYNAMIC_SMEM


@cuda
@pytest.mark.parametrize("q256", [1024, 832, 1088, 1536])
def test_the_two_e4m3_instructions_differ_by_accumulation_order_only(q256, monkeypatch):
    """The same stack on both E4M3 libraries, the same inputs: the products
    are the same exact values (an E4M3 byte widens to f16 exactly, and a
    product of two E4M3 values is exact in fp32), so the two answers differ
    only by where the fp32 sums round -- 16 products per ``m16n8k16``, 32 per
    ``m16n8k32``.  Each is within the derived bound of the fp64 definition
    (``fused_bound.dense_bound``, S = 1, which covers any order of K fp32
    additions), so they are within twice it of each other; the ratio is
    printed as the measured size of the difference."""
    stacks = _stacks("e4m3", q256=q256)
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "f16")
    f16 = _fused(_bundles("e4m3", stacks))
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3")
    mma8 = _fused(_bundles("e4m3", stacks))
    assert (f16.library, mma8.library) == ("e4m3", "e4m3mma")
    assert f16.launch_pair[1] != mma8.launch_pair[1]
    t = 71
    x = torch.randn(t, HIDDEN, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(9000 + q256)).bfloat16()
    ids, rw = _routes(t, TOP_K, 9100 + q256)
    gate, up, down = stacks
    a64 = _a64("e4m3", x)
    what = f"e4m3 q256={q256}"
    ratios = {}
    gu = {}
    for name, lane in (("f16", f16), ("mma8", mma8)):
        gu[name] = lane.gate_up(x, ids, rw, preserve=True)
    for half, stack, sl in (("gate", gate, slice(0, INTER)), ("up", up, slice(INTER, 2 * INTER))):
        refs, bounds = zip(*(fb.dense_bound("e4m3", a64, w, HIDDEN, 1) for w in _w64(stack, "e4m3")))
        r, b = _per_route(torch.stack(refs), ids), _per_route(torch.stack(bounds), ids)
        for name in gu:
            ratios[f"{half} {name}"] = fb.check_within(gu[name][..., sl], r, b, f"{what}: {half} {name}")
        ratios[f"{half} pair"] = fb.check_within(gu["mma8"][..., sl], gu["f16"][..., sl].double(), b,
                                                 f"{what}: {half} mma8 vs f16", scale=2.0)
        ratios[f"{half} equal"] = float((gu["mma8"][..., sl] == gu["f16"][..., sl]).double().mean())
    # stage 2 on ONE intermediate (the f16 lane's), both libraries
    act = _silu_and_mul(gu["f16"][..., :INTER].reshape(t * TOP_K, INTER),
                        gu["f16"][..., INTER:].reshape(t * TOP_K, INTER), clamp_limit=None)
    r_tok, b_tok = _down_bounds(stacks, "e4m3", act, ids, rw)
    dn = {name: lane.down_routes(act, ids, rw, route_input=True, round_routes=True)
          for name, lane in (("f16", f16), ("mma8", mma8))}
    for name in dn:
        ratios[f"down {name}"] = fb.check_within(dn[name], r_tok, b_tok, f"{what}: down {name}")
    ratios["down pair"] = fb.check_within(dn["mma8"], dn["f16"].double(), b_tok,
                                          f"{what}: down mma8 vs f16", scale=2.0)
    ratios["down equal"] = float((dn["mma8"] == dn["f16"]).double().mean())
    print(f"E4M3-MMA-PAIR {what} " + " ".join(f"{k.replace(' ', '_')}={v:.4f}" for k, v in ratios.items()))


# --- the wide superblock (tessera#741) ------------------------------------------

def test_the_superblock_width_is_a_host_choice_of_the_launch(monkeypatch):
    """``superblock_rows`` reads host integers and the environment only (so a
    captured forward records the width with its shapes).  128 routes exist on
    the E4M3 family's one-table launch in both libraries and on its gate/up
    launch on the E4M3 instruction; ``auto`` takes them on the E4M3
    instruction only, from ``WIDE_MIN_ROWS`` routed tokens and wherever they
    cut a dense launch's superblocks (rows of ``x`` past ``BM``, or past
    ``BM_T2`` with two terms; tessera#2586), ``1`` always, ``0`` never.  The
    wide A region is one
    more A tile per stage (8 KB on 16-bit tiles, 4 KB on 8-bit ones), which
    every launch that has the width holds at every slot it decodes; the
    published formula and the lanes' rates do not move."""
    wide_modes = {"value": (), "e4m3": (2,), "e4m3mma": (0, 1, 2)}
    monkeypatch.delenv(rf.ENV_WIDE, raising=False)
    for library, modes in wide_modes.items():
        for mode in (0, 1, 2):
            has = mode in modes
            assert rf.has_width(library, mode, rf.BM) and rf.has_width(library, mode, rf.BM_WIDE) == has
            assert not rf.has_width(library, mode, 96)
            take = has and library == "e4m3mma"                # auto widens on the E4M3 instruction only
            assert rf.superblock_rows(library, mode, rf.WIDE_MIN_ROWS) == (rf.BM_WIDE if take else rf.BM)
            assert rf.superblock_rows(library, mode, rf.WIDE_MIN_ROWS - 1) == rf.BM
    for terms, logical in (({}, rf.BM), ({"two_term": True}, rf.BM_T2)):
        for library, modes in wide_modes.items():
            take = library == "e4m3mma"
            for m in range(3 * rf.BM):
                assert rf.superblock_rows(library, 2, m, dense=True, **terms) \
                    == (rf.BM_WIDE if take and m > logical else rf.BM), (library, terms, m)
    monkeypatch.setenv(rf.ENV_WIDE, "1")
    for library, modes in wide_modes.items():
        assert [rf.superblock_rows(library, mode, 1) for mode in (0, 1, 2)] \
            == [rf.BM_WIDE if mode in modes else rf.BM for mode in (0, 1, 2)], library
    monkeypatch.setenv(rf.ENV_WIDE, "0")
    assert rf.superblock_rows("e4m3mma", 0, rf.WIDE_MIN_ROWS) == rf.BM
    assert rf.superblock_rows("e4m3mma", 2, rf.WIDE_MIN_ROWS, dense=True) == rf.BM
    monkeypatch.setenv(rf.ENV_WIDE, "yes")
    with pytest.raises(GrammarError, match=rf.ENV_WIDE):
        rf.superblock_rows("e4m3", 2, 1)
    for library, modes in wide_modes.items():
        mma8 = rf.library_mma8(library)
        # two more A tiles, and on the E4M3 instruction the activation ring's
        # raw tiles at twice the rows (A_RING_BYTES_MMA8 is its 64-route size)
        extra = rf.BM * rf.BK * 2 * (1 if mma8 else 2) + (rf.A_RING_BYTES_MMA8 if mma8 else 0)
        assert rf.a_region_bytes(rf.BM_WIDE, mma8=mma8) - rf.a_region_bytes(rf.BM, mma8=mma8) == extra
        for mode in modes:
            rates = rf.RATES if mode == 2 else rf.routed_lane_rates(library)
            for sw in sorted({rf._round_up_4(max(rf.slot_words_for_rate(r), 4)) for r in rates}):
                narrow = rf.launch_smem_bytes(mode, sw, mma8=mma8)
                wide = rf.launch_smem_bytes(mode, sw, mma8=mma8, bm=rf.BM_WIDE)
                assert wide == narrow + extra <= rf.SM121_MAX_DYNAMIC_SMEM, (library, mode, sw)
    # the 16-bit gate/up layout cannot hold it even at the smallest slot
    assert rf.smem_bytes(0, 4) + 8192 > rf.SM121_MAX_DYNAMIC_SMEM
    assert rf.smem_bytes(2, 16) == 70_928
    assert rf.ROUTED_LANE_RATES == rf.RATES


def test_the_dense_launch_asks_the_width_with_its_term_rows(monkeypatch):
    """The dense launch gives ``superblock_rows`` its term layout
    (tessera#2586): unsplit on the E4M3 instruction it widens past ``BM_T2``
    rows of ``x`` with two terms and past ``BM`` with one, and a split keeps
    ``BM``.  The library records the launch, so this runs without a device."""
    seen = []

    class Recorder:
        def dense_forward(self, _fp8, *planes):
            seen.append((planes[12], planes[16]))              # (k_split, bm)

        def dense_forward_roles_t2(self, *planes):
            seen.append((planes[12], planes[16]))

    monkeypatch.delenv(rf.ENV_WIDE, raising=False)
    monkeypatch.setattr(rf, "_ext", lambda _library: Recorder())
    monkeypatch.setattr(rf, "_sm_count", lambda _index: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    role = types.SimpleNamespace(fp8=True, library="e4m3mma", rows=rf.BN, cols=rf.BK, tile_words=0, slot_words=0,
                                 words=None, table16=None, init=None, has_init=None, wscale=None, runs=None,
                                 bdesc=None)
    for two_term, logical in ((True, rf.BM_T2), (False, rf.BM)):
        for split, m, want in ((1, logical, rf.BM), (1, logical + 1, rf.BM_WIDE), (2, logical + 1, rf.BM)):
            monkeypatch.setattr(rf, "dense_k_split", lambda *_a, _s=split, **_k: _s)
            x = torch.zeros((2, m, role.cols) if two_term else (m, role.cols))
            scale = torch.ones((2, m) if two_term else (m,))
            seen.clear()
            out = torch.empty(m, role.rows)
            if two_term:
                rf.dense_forward_roles_t2([role], x, scale, out)
            else:
                rf.dense_forward(role, x, scale, out, torch.zeros(1))
            assert seen == [(split, want)], (two_term, split, m)


def _skewed(ids):
    """Two thirds of the routes onto expert 0: superblocks of every fill."""
    return torch.where(ids < 3, torch.zeros_like(ids), ids)


#: (library id, q256): the GLM rungs on both E4M3 libraries -- rate 4 and the
#: two-run 3/4 and 4/5 tables -- and rates 7 and 8 on the E4M3 instruction,
#: whose wide gate/up launch runs the largest slot.
WIDE_CASES = ([(lib, q) for lib in ("e4m3", "e4m3mma") for q in (1024, 832, 1088)]
              + [("e4m3mma", q) for q in SLOT16_Q256])


@cuda
@pytest.mark.parametrize("family,q256", WIDE_CASES, indirect=["family"])
def test_wide_superblocks_are_bitwise_the_64_route_launch(family, q256, monkeypatch):
    """At 128-route superblocks every route's row sees the same MMAs in the
    same K order as at 64, and its own epilogue, so the forward (gate/up then
    down) and the teacher-forced ``gate_up`` and ``down_routes`` stages are
    the 64-route launch's bits: from one route to superblocks past 128 routes
    (300 x 3 routes, two thirds on one expert), so the last wide superblock
    of an expert holds fewer than 64 routes in some cases and more in
    others.  A forward captured at 128 replays to the eager
    64-route answer.  The oracle and bound tests hold the 64-route launch, so
    this carries them over."""
    stacks = _stacks(family, q256=q256)
    fused = _fused(_bundles(family, stacks))
    fills = set()
    for t, skew in ((1, False), (40, False), (71, True), (150, False), (300, True)):
        x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
        ids, rw = _routes(t, TOP_K, 4100 + t)
        if skew:
            ids = _skewed(ids)
        fills |= {c % rf.BM_WIDE or rf.BM_WIDE for c in torch.bincount(ids.reshape(-1).long()).tolist() if c}
        act = torch.randn(t * TOP_K, INTER, device="cuda").bfloat16()
        got = {}
        for setting in ("0", "1"):
            monkeypatch.setenv(rf.ENV_WIDE, setting)
            got[setting] = (fused(x, ids, rw), fused.gate_up(x, ids, rw, preserve=True),
                            fused.down_routes(act, ids, rw))
        for name, narrow, wide in zip(("forward", "gate_up", "down_routes"), got["0"], got["1"]):
            assert torch.equal(wide, narrow), (family, q256, t, skew, name)
    assert min(fills) < rf.BM < max(fills), fills
    t = 300
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, TOP_K, 4500)
    ids = _skewed(ids)
    monkeypatch.setenv(rf.ENV_WIDE, "0")
    eager = fused(x, ids, rw)
    monkeypatch.setenv(rf.ENV_WIDE, "1")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fused(x, ids, rw)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused(x, ids, rw)
    for _ in range(2):
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager), (family, q256)


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_the_routed_width_reaches_the_launches_that_have_it(family, monkeypatch):
    """The ``bm`` each launch receives under ``TESSERA_ROUTED_FUSED_WIDE``:
    128 under ``1`` on the launches ``has_width`` names (down in the E4M3
    family, gate/up too on the E4M3 instruction), 64 everywhere else and
    under ``0``; and the superblock prefix a launch receives counts
    superblocks of that width.  The uniform forward launches through the
    module its kernel bound at load, so the spy replaces that module."""
    fused = _fused(_bundles(family, _stacks(family, cut=False)))
    assert fused.uniform is not None, "one class binds the uniform kernel"
    lib = fused.uniform.module
    seen = []

    class Spy:
        def __getattr__(self, name):
            return getattr(lib, name)

        def routed_fused_forward(self, *args):
            mode, item_off, bm = int(args[0]), args[-9], int(args[-1])
            seen.append((mode, bm, [int(v) for v in item_off.tolist()]))
            return lib.routed_fused_forward(*args)

    fused = dataclasses.replace(fused, uniform=dataclasses.replace(fused.uniform, module=Spy()))
    t = 300
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, TOP_K, 4600)
    ids = _skewed(ids)
    counts = torch.bincount(ids.reshape(-1).long(), minlength=EXPERTS).tolist()

    def off(bm):
        out = [0]
        for c in counts:
            out.append(out[-1] + -(-c // bm))
        return out

    for setting in ("1", "0"):
        monkeypatch.setenv(rf.ENV_WIDE, setting)
        want = [(mode, bm, off(bm)) for mode in (0, 2)
                for bm in [rf.BM_WIDE if setting == "1" and rf.has_width(fused.library, mode, rf.BM_WIDE)
                           else rf.BM]]
        seen.clear()
        fused(x, ids, rw)
        assert seen == want, (fused.library, setting)


# --- random fractional mixes inside every run table (tessera#750) ----------------

#: A rung's kernel is its run table: one column rate, or two adjacent ones
#: (``grammar.rate_set``).  The mix fraction -- how many columns take the upper
#: rate, and which -- is runtime data (the run pair's ``n_lo``/``w_hi`` and the
#: block descriptors), so one kernel serves every rung between two whole rates.
#: These tests attest that claim per (library, pair): at random rungs inside the
#: pair, placed at random per expert and projection, every one-hot product
#: decodes bitwise (the gate/up and down launches, both build paths), the fused
#: forward is its staged composition within the derived bounds, and the forward
#: replays in a CUDA graph.  The contract's ``allowable_rungs`` rule names the
#: pairs this covers.
MIX_DRAWS = 4

from fractions import Fraction                            # noqa: E402

from tessera.grammar import rate_set                      # noqa: E402


def _mix_pairs(library):
    """The adjacent pairs whose both rates the library's gate/up launch reaches."""
    rates = rf.routed_lane_rates(library)
    return [r for r in rates if r + 1 in rates]


MIX_CASES = [(lib, r) for lib in LIBRARY_IDS for r in _mix_pairs(lib)]


def _mix_rungs(r, step, seed, draws=MIX_DRAWS):
    """``draws`` rungs strictly inside ``(256 r, 256 (r + 1))`` on ``step``: the
    two extremes (one ``step`` of upper-rate columns, and one ``step`` short
    of all of them) and random interior ones from a fixed seed."""
    import random

    lo, hi = 256 * r + step, 256 * (r + 1) - step
    rng = random.Random(seed)
    inner = rng.sample(range(lo + step, hi, step), draws - 2)
    return [lo, hi] + sorted(inner)


def _shuffle(schedule, seed):
    """A random arrangement of ``schedule``'s rates: same counts, new places."""
    g = torch.Generator().manual_seed(seed)
    return tuple(schedule[i] for i in torch.randperm(len(schedule), generator=g).tolist())


def _replays(fused, t=40, seed=31):
    x = torch.randn(t, HIDDEN, device="cuda").bfloat16()
    ids, rw = _routes(t, TOP_K, seed)
    eager = fused(x, ids, rw)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fused(x, ids, rw)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused(x, ids, rw)
    for _ in range(2):
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager)


@cuda
@pytest.mark.parametrize("family,r", MIX_CASES, indirect=["family"])
def test_random_mixes_inside_every_pair_decode_exactly(family, r):
    """Every rung of the pair ``(r, r + 1)`` runs the pair's one kernel.  The
    rungs are on a step of 4 (256 and 576 columns realise them exactly), and
    each projection places its upper-rate columns at random -- one placement
    per projection, which is what a grouped stack holds (``window_gemm_grouped``
    refuses experts whose packed layouts differ), and a different one for gate
    and up, whose column orders the gate/up launch maps separately -- so the
    block descriptors hold every in-block split from all-low to all-high."""
    for i, q256 in enumerate(_mix_rungs(r, 4, 7500 + 16 * r)):
        assert rate_set(Fraction(q256, 256), cap=8) == (r, r + 1), q256

        def place(schedule, s, i=i, q256=q256):
            projection = (s - 300) // 10            # _stacks: gate 300+e, up 310+e, down 320+e
            return _shuffle(schedule, 7919 * q256 + 97 * projection + i)

        stacks = _stacks(family, q256=q256, place=place)
        assert {len(set(e.rates)) for e in stacks[0] + stacks[2]} == {2}, q256
        assert len({e.rates for e in stacks[0]}) == 1, "one placement per projection"
        assert stacks[0][0].rates != stacks[1][0].rates, "gate and up should differ"
        for build in ("prepare", "axis"):
            _decode_exact(family, q256, build, place=place)
        _rate_bound(family, q256, place=place)
        _replays(_fused(_bundles(family, stacks)), seed=7600 + q256)


def test_ampere_mma_selection(monkeypatch):
    for token, library in [(None, "e4m3mma"), ("sm_86", "e4m3"), ("sm_89", "e4m3mma"), ("sm_121", "e4m3mma")]:
        monkeypatch.delenv(rf.ENV_E4M3_MMA, raising=False)
        assert rf.library_for("e4m3", token=token) == library
        monkeypatch.setenv(rf.ENV_E4M3_MMA, "auto")
        assert rf.library_for("e4m3", token=token) == library
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3")
    with pytest.raises(ValueError, match="sm_89.*sm_86"):
        rf.library_for("e4m3", token="sm_86")


@pytest.mark.parametrize("token", ["sm_100", "sm_103", "sm_110", "sm_86"])
def test_fp4_refuses_targets_without_block_scaled_mma_sync(token):
    with pytest.raises(ValueError, match=f"sm_120a or sm_121a.*{token}"):
        rf._cflags(token, False, fp4=True)


def test_ampere_build_targets():
    with pytest.raises(ValueError, match="sm_89.*sm_86"):
        rf._cflags("sm_86", True, True)
    for fp8 in (False, True):
        assert "arch=compute_86,code=sm_86" in rf._cflags("sm_86", fp8)


# --- shared decode tables (tessera#2560) ------------------------------------------

def _table_layout(bundles, family, layout):
    """The stack with its decode tables rewritten from expert 0's gate table
    (rolled by a per-expert shift): ``shared`` (one table for every expert
    and projection), ``gate_up`` (gate and up read one table per expert, down
    another), ``uniform_up`` (one table per projection, up's differs),
    ``per_expert_up`` (up one row per expert, gate and down one table: each
    table reloads on its own stride), ``indexed_gate_up`` (gate and up read two
    rows by one index, tessera#3212), ``indexed_crossed`` (gate, up and down
    each read two rows by their own index), or the stack's own (``natural``)."""
    if layout == "natural":
        return bundles
    e = bundles.gate.experts
    name = "table_all" if family == "value" else "codes_all"
    row = getattr(bundles.gate, name)[0]
    shifts = {"shared": ((0,) * e,) * 3,
              "gate_up": (tuple(range(e)), tuple(range(e)), tuple(range(7, 7 + e))),
              "uniform_up": ((0,) * e, (3,) * e, (0,) * e),
              "per_expert_up": ((0,) * e, tuple(range(e)), (0,) * e),
              "indexed_gate_up": ((0, 3, 0, 3, 3), (0, 3, 0, 3, 3), (0,) * e),
              "indexed_crossed": ((0, 3, 0, 3, 3), (3, 0, 3, 0, 0), (3, 3, 0, 0, 3))}[layout]
    native = {} if family == "value" else {
        "native_all": bundles.gate.native_all[:1].expand(e, -1).contiguous()}
    new = [dataclasses.replace(b, **{name: torch.stack([torch.roll(row, k) for k in s]).contiguous()}, **native)
           for b, s in zip((bundles.gate, bundles.up, bundles.down), shifts)]
    return dataclasses.replace(bundles, gate=new[0], up=new[1], down=new[2])


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
@pytest.mark.parametrize("q256", [1024, 960])
@pytest.mark.parametrize("layout,rows", [("shared", (1, 1, 1)), ("gate_up", (EXPERTS,) * 3),
                                         ("uniform_up", (1, 1, 1)), ("per_expert_up", (1, EXPERTS, 1)),
                                         ("indexed_gate_up", None), ("indexed_crossed", None), ("natural", None)])
@pytest.mark.parametrize("wide", ["0", "1"])
def test_shared_tables_serve_the_bits_of_distinct_tables(family, q256, layout, rows, wide, monkeypatch):
    """The held tables (one ``[1, 2^L]`` row, gate and up one tensor, one
    shared-memory table, loaded once per CTA) give the same output bits as
    the same tables passed as three distinct ``[E, 2^L]`` copies: mode 0 and
    2 (the forward), mode 1 (``gate_up``) and the routed down alone, eager
    and graph replay, one-run (1024) and two-run (960), 64- and (where the
    library has them) 128-route superblocks.  Outputs compare as int16, so a
    signed zero counts.  The held owner launches first, so a shared launch
    opts its specialization in before the distinct one does (8e08af566).
    The paired K32 schedule is a separate build (``TESSERA_ROUTED_FUSED_
    PAIRED_K32=1``) and is not reached here."""
    monkeypatch.setenv(rf.ENV_WIDE, wide)
    bundles = _table_layout(_bundles(family, _stacks(family, q256=q256)), family, layout)
    fused = _fused(bundles)
    held = (fused.table_gate, fused.table_up, fused.table_down)
    if rows is not None:
        assert tuple(int(t.shape[0]) for t in held) == rows
    if layout.startswith("indexed"):
        (c,) = fused.classes
        assert c.table_gate is c.table_up and c.table_gate.shape[0] == 2
        assert (c.table_idx_gate is c.table_idx_up) == (layout == "indexed_gate_up")
    elif layout != "natural":
        assert (fused.table_gate is fused.table_up) == (layout in ("shared", "gate_up"))
        assert (fused.table_down is fused.table_gate) == (layout != "gate_up")

    def distinct_tables(tables, experts, classes):
        held = tuple(t.expand(experts, -1).clone() for t in tables)
        return held, [held], [(None,) * len(held)]

    monkeypatch.setattr(rf, "indexed_table_banks", distinct_tables)
    distinct = _fused(bundles)
    assert all(int(t.shape[0]) == EXPERTS for t in (distinct.table_gate, distinct.table_up, distinct.table_down))
    assert distinct.table_gate.data_ptr() != distinct.table_up.data_ptr()
    t = 197
    x = torch.randn(t, HIDDEN, generator=torch.Generator().manual_seed(5)).to("cuda", torch.bfloat16)
    ids, rw = _routes(t, TOP_K, 31)
    act = torch.randn(t * TOP_K, INTER, generator=torch.Generator().manual_seed(6)).to("cuda", torch.bfloat16)
    held = (fused(x, ids, rw), fused.gate_up(x, ids, rw), fused.down_routes(act, ids, rw))
    for got, want in zip(held, (distinct(x, ids, rw), distinct.gate_up(x, ids, rw),
                                distinct.down_routes(act, ids, rw))):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    eager = distinct(x, ids, rw)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fused(x, ids, rw)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused(x, ids, rw)
    captured.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), eager.view(torch.int16))


@cuda
@pytest.mark.parametrize("family", LIBRARY_IDS, indirect=True)
def test_views_of_one_storage_are_two_tables_and_a_bad_index_is_refused(family):
    """tessera#3212: gate/up sharing needs one storage, one row count and one
    index, so one storage seen at two shapes (two views of a bank) is read as
    two tables and serves the held layout's bits; the host refuses a malformed
    table index by name."""
    fused = _fused(_table_layout(_bundles(family, _stacks(family)), family, "shared"))
    whole = fused.uniform.gate.table.expand(EXPERTS, -1).contiguous()
    uniform = dataclasses.replace(fused.uniform, gate=dataclasses.replace(fused.uniform.gate, table=whole),
                                  up=dataclasses.replace(fused.uniform.up, table=whole[:1]))
    aliased = dataclasses.replace(fused, uniform=uniform)
    t = 37
    x = torch.randn(t, HIDDEN, generator=torch.Generator().manual_seed(8)).to("cuda", torch.bfloat16)
    ids, rw = _routes(t, TOP_K, 9)
    assert torch.equal(aliased.gate_up(x, ids, rw).view(torch.int16), fused.gate_up(x, ids, rw).view(torch.int16))
    indexed = _fused(_table_layout(_bundles(family, _stacks(family)), family, "indexed_crossed"))
    gate = indexed.uniform.gate
    for bad in (gate.table_idx.long(), gate.table_idx[:-1], gate.table_idx.cpu()):
        broken = dataclasses.replace(indexed, uniform=dataclasses.replace(
            indexed.uniform, gate=dataclasses.replace(gate, table_idx=bad)))
        with pytest.raises(RuntimeError, match="table_idx0 must"):
            broken.gate_up(x, ids, rw)


def test_every_superblock_width_skips_empty_blocks_inside_its_barriers():
    """tessera#3092: no width runs a consumer block wholly past ``mb``; every barrier stays unconditional."""
    source = (Path(rf.__file__).with_name("serving") / "csrc" / "routed_fused_window.cu").read_text()
    kernel = source[source.index("__global__ void __launch_bounds__(THREADS, 1) routed_fused_kernel"):]
    consumer = kernel[kernel.index("// ------------------------------------------------------------ consumers"):
                      kernel.index("\nnamespace fp4")]
    live = consumer[consumer.index("const int live ="):]
    assert live[:live.index(";")].startswith("const int live = min(MI, max(0, (mb - ")
    wait = "if (ic > 0) bar_sync(BAR_FULL0 + stage, THREADS);\n"
    start = consumer.index("{", consumer.index(wait) + len(wait))
    assert consumer[consumer.index(wait) + len(wait):start].strip() == "if (live > 0)"
    end, depth = start + 1, 1
    while depth:
        depth += (consumer[end] == "{") - (consumer[end] == "}")
        end += 1
    guarded = consumer[start:end]
    assert "bar_" not in guarded
    assert consumer[end:].lstrip().startswith("bar_arrive(BAR_EMPTY0 + stage, THREADS);")
    for op in ("mma16832_e4m3(", "mma16816<", "ldmatrix_x4(", "ldmatrix_x4_trans("):
        assert consumer.count(op) == guarded.count(op) > 0, op
