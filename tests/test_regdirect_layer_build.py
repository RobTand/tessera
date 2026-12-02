"""``regdirect_routed.layer_stacks`` reads the class build's construction planes exactly.

Bundles are laid out as the routed loader lays them (tile-order words of the documented layout,
rate-sorted permutation, runs, permuted start states, composed byte tables).  The fragment stacks
built from them must decode, through the fragment planes alone, to the window replay of the
original codes: mixed R3/R4 k-steps, one expert with a TP-cut start state.  CPU only.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

from tessera import fragment_wire
from tessera import regdirect_routed as rr
from tessera.decode import replay_window
from tessera.errors import GrammarError
from tessera.window_gemm_grouped import PreparedGroupedWindowGemm
from window_pack_reference import pack_bitstream

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "regdirect_stage1"))
from fragment_synth import reference_decode  # noqa: E402

E = 3
SHAPES = {"gate": (256, 256), "up": (256, 256), "down": (512, 128)}


def _rates(cols, block, seed):
    g = torch.Generator().manual_seed(seed)
    per = [3 + int(torch.randint(0, 2, (1,), generator=g)) for _ in range(cols // block)]
    return tuple(r for r in per for _ in range(block))


def _bundle(name, rates_per_expert, seed):
    rows, cols = SHAPES[name]
    g = torch.Generator().manual_seed(seed)
    reps, codes, starts, has = [], [], [], []
    for e, rates in enumerate(rates_per_expert):
        body = torch.stack([torch.randint(0, 1 << r, (rows,), generator=g) for r in rates], 1)
        reps.append(pack_bitstream(body, rates))
        codes.append(body)
        start = torch.randint(0, 1 << 14, (cols,), generator=g) if e == 1 else torch.zeros(cols, dtype=torch.int64)
        starts.append(start)
        has.append(int(e == 1))
    word_off = torch.tensor([0] + [r.words.numel() for r in reps][:-1]).cumsum(0).to(torch.int32)
    run_len = torch.tensor([r.runs.reshape(-1, 4).shape[0] for r in reps])
    run_off = torch.cat([torch.zeros(1, dtype=torch.int64), run_len.cumsum(0)]).to(torch.int32)
    native = torch.randint(0, 256, (E, 256), generator=g, dtype=torch.int64)
    native[(native & 127) == 127] = 126
    bundle = PreparedGroupedWindowGemm(
        words_all=torch.cat([r.words for r in reps]), table_all=None,
        codes_all=torch.randint(0, 256, (E, 1 << 14), generator=g, dtype=torch.int64).to(torch.uint8),
        native_all=native.to(torch.uint8), scale_all=torch.rand(E, rows, generator=g),
        runs_all=torch.cat([r.runs.reshape(-1, 4) for r in reps]),
        init_all=torch.stack([s[r.perm.long()] for s, r in zip(starts, reps)]).to(torch.int32),
        has_init=torch.tensor(has, dtype=torch.int32), word_off=word_off,
        tile_words=torch.tensor([r.tile_words for r in reps], dtype=torch.int32),
        total_words=torch.tensor([r.words.numel() for r in reps], dtype=torch.int32), run_off=run_off,
        perm_all=torch.stack([r.perm for r in reps]), rows=rows, cols=cols, experts=E, window_bits=14,
        family="e4m3", block_m=64, block_n=64, block_k=64)
    return bundle, codes, starts


def _table(bundle):
    return torch.gather(bundle.native_all, 1, bundle.codes_all.long()).contiguous()


def _expected(table, codes, rates, start):
    out = torch.empty(codes.shape, dtype=torch.uint8)
    for rate in sorted(set(rates)):
        cols = torch.tensor([j for j, r in enumerate(rates) if r == rate])
        state = replay_window(codes[:, cols], 14, rate, start[cols])
        out[:, cols] = table[state]
    return out


def test_layer_stacks_decode_to_the_window_replay_of_the_bundle_codes():
    gu_rates = [_rates(256, 32, 10 + e) for e in range(E)]
    down_rates = [_rates(128, 64, 20 + e) for e in range(E)]
    (gate, gc, gs), (up, uc, us) = _bundle("gate", gu_rates, 1), _bundle("up", gu_rates, 2)
    down, dc, ds = _bundle("down", down_rates, 3)
    tables = tuple(_table(b) for b in (gate, up, down))
    stacks = rr.layer_stacks(gate, up, down, tables)
    for e in range(E):
        got = reference_decode(stacks[0], e)
        assert torch.equal(got[0], _expected(tables[0][e], gc[e], gu_rates[e], gs[e]))
        assert torch.equal(got[1], _expected(tables[1][e], uc[e], gu_rates[e], us[e]))
        got = reference_decode(stacks[2], e)
        assert torch.equal(got[0], _expected(tables[2][e], dc[e], down_rates[e], ds[e]))
    assert torch.equal(stacks[0]["wscale"][1, 0], gate.scale_all[1])


def test_layer_stacks_refuse_a_table_the_register_direct_kernel_does_not_read():
    gate, up, down, _, _ = _layer()
    f16 = tuple(torch.zeros(E, 1 << 14, dtype=torch.int16) for _ in range(3))
    with pytest.raises(GrammarError, match="compose_table8"):
        rr.layer_stacks(gate, up, down, f16)


def _layer(gu_rates=None):
    if gu_rates is None:
        gu_rates = [_rates(256, 32, 10 + e) for e in range(E)]
    down_rates = [_rates(128, 64, 20 + e) for e in range(E)]
    gate, up, down = _bundle("gate", gu_rates, 1)[0], _bundle("up", gu_rates, 2)[0], _bundle("down", down_rates, 3)[0]
    rungs = {e: tuple(sum(r) * 256 // len(r) for r in (gu_rates[e], gu_rates[e], down_rates[e])) for e in range(E)}
    return gate, up, down, tuple(_table(b) for b in (gate, up, down)), rungs


def test_layer_stacks_require_each_expert_to_spend_its_class_rung():
    gate, up, down, tables, rungs = _layer()
    rr.layer_stacks(gate, up, down, tables, rungs)
    wrong = dict(rungs)
    wrong[1] = (rungs[1][0], rungs[1][1], rungs[1][2] + 16)
    with pytest.raises(GrammarError, match="class declares"):
        rr.layer_stacks(gate, up, down, tables, wrong)


def test_rate_and_history_geometry_derived_from_fragment_wire():
    assert rr.SUPPORTED_RATES == fragment_wire.FRAGMENT_RATES
    assert not hasattr(rr, "HIST_LANES")
    assert [rr.history_lanes(r) for r in rr.SUPPORTED_RATES] == [12, 8, 8, 8]


def test_pack_rate_validates_fragment_rates_and_ksa_with_grammar_error():
    for ra in fragment_wire.FRAGMENT_RATES:
        for rb in fragment_wire.FRAGMENT_RATES:
            for ksa in (0, 1, rr.KS_MAX):
                packed = rr.pack_rate(ra, rb, ksa)
                assert (packed & 15, (packed >> 4) & 15, packed >> 8) == (ra, rb, ksa)
    for bad in ((0, 3, 1), (1, 3, 1), (6, 3, 1), (3, 1, 1), (3, 6, 1), (3, 4, -1), (3, 4, rr.KS_MAX + 1),
                (True, 3, 1), (3, 4, False)):
        with pytest.raises(GrammarError):
            rr.pack_rate(*bad)


@pytest.mark.parametrize("pair", [(2, 2), (5, 5), (2, 3), (4, 5), (2, 5)])
def test_layer_stacks_serve_r2_through_r5_and_mixed_pairs(pair):
    ra, rb = pair
    gu_cols, dn_cols = SHAPES["gate"][1], SHAPES["down"][1]
    gu_pattern = (ra,) * (gu_cols // 2) + (rb,) * (gu_cols // 2)
    dn_pattern = (ra,) * (dn_cols // 2) + (rb,) * (dn_cols // 2)
    gu_rates = [gu_pattern] * E
    dn_rates = [dn_pattern] * E
    (gate, gc, gs), (up, uc, us) = _bundle("gate", gu_rates, 11), _bundle("up", gu_rates, 12)
    down, dc, ds = _bundle("down", dn_rates, 13)
    tables = tuple(_table(b) for b in (gate, up, down))
    rungs = {e: tuple(sum(r) * 256 // len(r) for r in (gu_rates[e], gu_rates[e], dn_rates[e])) for e in range(E)}
    stacks = rr.layer_stacks(gate, up, down, tables, rungs)
    for mode, stack in stacks.items():
        rr.FragmentStack(**stack)
    for e in range(E):
        got = reference_decode(stacks[0], e)
        fw_gu = fragment_wire.repack_codes(torch.stack([gc[e], uc[e]]), gu_rates[e], projection_group="gate_up",
                                           start_state=torch.stack([gs[e], us[e]]) if e == 1 else None)
        dec_gu = fragment_wire.decode_fragment(fw_gu, torch.stack([tables[0][e], tables[1][e]])).reshape(2, *gc[e].shape)
        assert torch.equal(got, dec_gu)
        assert torch.equal(got[0], _expected(tables[0][e], gc[e], gu_rates[e], gs[e]))
        assert torch.equal(got[1], _expected(tables[1][e], uc[e], gu_rates[e], us[e]))
        got_dn = reference_decode(stacks[2], e)
        fw_dn = fragment_wire.repack_codes(dc[e].unsqueeze(0), dn_rates[e], projection_group="down",
                                           start_state=ds[e].unsqueeze(0) if e == 1 else None)
        dec_dn = fragment_wire.decode_fragment(fw_dn, tables[2][e].unsqueeze(0)).unsqueeze(0)
        assert torch.equal(got_dn, dec_dn)
        assert torch.equal(got_dn[0], _expected(tables[2][e], dc[e], dn_rates[e], ds[e]))


@pytest.mark.parametrize("rate", [1, 6])
def test_layer_stacks_refuse_unsupported_rate(rate):
    cols = SHAPES["gate"][1]
    layer = _layer([(3,) * cols] * (E - 1) + [(rate,) * cols])
    with pytest.raises(GrammarError, match=f"rate {rate}"):
        rr.layer_stacks(*layer)


def test_fragment_stack_refuses_three_rate_expert():
    cols = 32 * 3
    rates = (2,) * 32 + (3,) * 32 + (4,) * 32
    codes = torch.zeros(2, 128, cols, dtype=torch.int64)
    table = torch.zeros(2, 1 << 14, dtype=torch.uint8)
    scale = torch.ones(2, 128, dtype=torch.float32)
    with pytest.raises(GrammarError, match="at most two rates"):
        rr.fragment_stack(0, [(codes, rates, None, table, scale)])


@pytest.mark.parametrize("bad_packed", [
    1 | (3 << 4) | (2 << 8),
    6 | (3 << 4) | (2 << 8),
    3 | (1 << 4) | (2 << 8),
    3 | (6 << 4) | (2 << 8),
    3 | (4 << 4) | (-1 << 8),
    3 | (4 << 4) | (5 << 8),
])
def test_fragment_stack_post_init_refuses_invalid_rate_profile(bad_packed):
    cols = 128
    rates = (3,) * 64 + (4,) * 64
    codes = torch.zeros(2, 128, cols, dtype=torch.int64)
    table = torch.zeros(2, 1 << 14, dtype=torch.uint8)
    scale = torch.ones(2, 128, dtype=torch.float32)
    planes = rr.fragment_stack(0, [(codes, rates, None, table, scale)])
    planes["rate"] = torch.tensor([bad_packed], dtype=torch.int32)
    with pytest.raises(GrammarError, match="rates|ksa"):
        rr.FragmentStack(**planes)


def test_fragment_stack_post_init_refuses_undersized_wire_or_hist():
    cols = 128
    rates = (2,) * 64 + (5,) * 64
    codes = torch.zeros(2, 128, cols, dtype=torch.int64)
    table = torch.zeros(2, 1 << 14, dtype=torch.uint8)
    scale = torch.ones(2, 128, dtype=torch.float32)
    planes = rr.fragment_stack(0, [(codes, rates, None, table, scale)])
    rr.FragmentStack(**planes)
    short_wire = dict(planes, wire=planes["wire"][:-1])
    with pytest.raises(GrammarError, match="wire"):
        rr.FragmentStack(**short_wire)
    short_hist = dict(planes, hist=planes["hist"][:-1])
    with pytest.raises(GrammarError, match="hist"):
        rr.FragmentStack(**short_hist)


def _two_expert_planes(mode: int = 0, pairs: tuple[tuple[int, int], tuple[int, int]] = ((2, 5), (3, 4))):
    projs = rr.TABLES[mode]
    ng = rr.GROUPS[mode]
    rows = rr.TILE * 2
    cols = 4 * ng * rr.KSTEP
    half = cols // 2
    expert_inputs = []
    for ra, rb in pairs:
        rates = (ra,) * half + (rb,) * (cols - half)
        codes = torch.zeros(projs, rows, cols, dtype=torch.int64)
        table = torch.zeros(projs, 1 << 14, dtype=torch.uint8)
        scale = torch.ones(projs, rows, dtype=torch.float32)
        expert_inputs.append((codes, rates, None, table, scale))
    return rr.fragment_stack(mode, expert_inputs)


@pytest.mark.parametrize("mode,pairs", [
    (0, ((2, 2), (5, 5))),
    (0, ((2, 5), (3, 4))),
    (2, ((2, 3), (4, 5))),
])
def test_fragment_stack_post_init_accepts_valid_prefix_offsets_across_r2_to_r5(mode, pairs):
    planes = _two_expert_planes(mode, pairs)
    stack = rr.FragmentStack(**planes)
    assert stack.expert_word0[0].item() == 0
    assert stack.expert_hist0[0].item() == 0
    assert stack.expert_word0[1].item() > 0
    assert stack.expert_hist0[1].item() > 0


@pytest.mark.parametrize("field,bad_fn", [
    ("expert_word0", lambda off, total: torch.tensor([-1, int(off[1])], dtype=torch.int64)),
    ("expert_word0", lambda off, total: torch.tensor([0, -1], dtype=torch.int64)),
    ("expert_word0", lambda off, total: torch.tensor([0, total], dtype=torch.int64)),
    ("expert_word0", lambda off, total: torch.tensor([0, total + 1024], dtype=torch.int64)),
    ("expert_hist0", lambda off, total: torch.tensor([-1, int(off[1])], dtype=torch.int64)),
    ("expert_hist0", lambda off, total: torch.tensor([0, -1], dtype=torch.int64)),
    ("expert_hist0", lambda off, total: torch.tensor([0, total], dtype=torch.int64)),
    ("expert_hist0", lambda off, total: torch.tensor([0, total + 64], dtype=torch.int64)),
])
def test_fragment_stack_post_init_refuses_negative_and_out_of_range_offsets(field, bad_fn):
    planes = _two_expert_planes(0, ((2, 5), (3, 4)))
    rr.FragmentStack(**planes)
    total = planes["wire" if field == "expert_word0" else "hist"].numel()
    bad = dict(planes)
    bad[field] = bad_fn(planes[field], total)
    with pytest.raises(GrammarError, match=field):
        rr.FragmentStack(**bad)


@pytest.mark.parametrize("field,bad_fn", [
    ("expert_word0", lambda off: torch.tensor([int(off[1]), 0], dtype=torch.int64)),
    ("expert_word0", lambda off: torch.tensor([0, 0], dtype=torch.int64)),
    ("expert_word0", lambda off: torch.tensor([0, int(off[1]) - 1], dtype=torch.int64)),
    ("expert_word0", lambda off: torch.tensor([0, int(off[1]) + 1], dtype=torch.int64)),
    ("expert_word0", lambda off: torch.tensor([1, int(off[1])], dtype=torch.int64)),
    ("expert_hist0", lambda off: torch.tensor([int(off[1]), 0], dtype=torch.int64)),
    ("expert_hist0", lambda off: torch.tensor([0, 0], dtype=torch.int64)),
    ("expert_hist0", lambda off: torch.tensor([0, int(off[1]) - 1], dtype=torch.int64)),
    ("expert_hist0", lambda off: torch.tensor([0, int(off[1]) + 1], dtype=torch.int64)),
    ("expert_hist0", lambda off: torch.tensor([1, int(off[1])], dtype=torch.int64)),
])
def test_fragment_stack_post_init_refuses_non_prefix_sum_offsets_with_matching_totals(field, bad_fn):
    planes = _two_expert_planes(0, ((2, 5), (3, 4)))
    rr.FragmentStack(**planes)
    bad = dict(planes)
    bad[field] = bad_fn(planes[field])
    assert bad["wire"].numel() == planes["wire"].numel()
    assert bad["hist"].numel() == planes["hist"].numel()
    with pytest.raises(GrammarError, match=field):
        rr.FragmentStack(**bad)


@pytest.mark.parametrize("field", ["expert_word0", "expert_hist0"])
@pytest.mark.parametrize("bad_fn", [
    lambda t: t.to(torch.int32),
    lambda t: t.unsqueeze(1),
    lambda t: t[:-1],
    lambda t: torch.cat([t, t[:1]]),
])
def test_fragment_stack_post_init_refuses_bad_offset_dtype_or_shape(field, bad_fn):
    planes = _two_expert_planes(0, ((2, 5), (3, 4)))
    rr.FragmentStack(**planes)
    bad = dict(planes)
    bad[field] = bad_fn(planes[field])
    with pytest.raises(GrammarError, match=field):
        rr.FragmentStack(**bad)


def test_a_bresenham_mixed_unit_is_refused_by_name():
    """A mixed rung placed per column (Bresenham) splits k-steps; the fragment wire needs one
    rate per 32-column k-step, so the layer build refuses it before any launch."""
    mixed = tuple(3 if c % 2 else 4 for c in range(256))
    layer = _layer([mixed] * E)
    with pytest.raises(GrammarError, match="k-step"):
        rr.layer_stacks(*layer)

def test_with_zero_row_copies_live_bytes_and_clears_only_the_sentinel():
    from torch.utils._python_dispatch import TorchDispatchMode

    cleared = []

    class TraceZeros(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.zeros.default, torch.ops.aten.zero_.default):
                cleared.append(result.numel())
            return result

    x = torch.arange(24, dtype=torch.uint8).reshape(4, 6)[:, ::2]
    with TraceZeros():
        actual = rr.with_zero_row(x)
    assert torch.equal(actual[:-1], x)
    assert torch.equal(actual[-1], torch.zeros_like(x[0]))
    assert cleared == [x.shape[1]]


def test_validate_planes_cpu_matches_fragment_stack_rules():
    planes_dict = _two_expert_planes(0, ((2, 5), (3, 4)))
    stack = rr.FragmentStack(**planes_dict)
    good = stack.planes()
    need_wire, need_hist = rr.validate_planes(0, good)
    assert need_wire == stack.wire.numel()
    assert need_hist == stack.hist.numel()

    for bad_packed in (1 | (3 << 4) | (2 << 8), 3 | (6 << 4) | (2 << 8), 3 | (4 << 4) | (5 << 8)):
        bad = list(good)
        bad[rr.PAYLOAD_FIELDS.index("rate")] = torch.tensor([bad_packed, int(stack.rate[1])], dtype=torch.int32)
        with pytest.raises(GrammarError, match="rates|ksa"):
            rr.validate_planes(0, bad)

    for field in ("expert_word0", "expert_hist0"):
        bad = list(good)
        idx = rr.PAYLOAD_FIELDS.index(field)
        orig = good[idx]
        bad[idx] = torch.tensor([0, int(orig[1]) + 1], dtype=torch.int64)
        with pytest.raises(GrammarError, match=field):
            rr.validate_planes(0, bad)

    short_wire = list(good)
    short_wire[rr.PAYLOAD_FIELDS.index("wire")] = stack.wire[:-1]
    with pytest.raises(GrammarError, match="wire"):
        rr.validate_planes(0, short_wire)
    short_hist = list(good)
    short_hist[rr.PAYLOAD_FIELDS.index("hist")] = stack.hist[:-1]
    with pytest.raises(GrammarError, match="hist"):
        rr.validate_planes(0, short_hist)

    noncontig_wire = list(good)
    noncontig_wire[rr.PAYLOAD_FIELDS.index("wire")] = torch.empty(stack.wire.numel() * 2, dtype=torch.int32)[::2]
    with pytest.raises(GrammarError, match="contiguous"):
        rr.validate_planes(0, noncontig_wire)

    bad_rows = list(good)
    bad_rows[rr.PAYLOAD_FIELDS.index("wscale")] = stack.wscale[:, :, :-1]
    with pytest.raises(GrammarError, match="multiple of 128"):
        rr.validate_planes(0, bad_rows)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("entry", ["stack", "planes"])
@pytest.mark.parametrize("kind", [
    "negative", "upper_bound", "duplicate", "dtype", "noncontiguous", "layout", "device",
])
def test_kperm_validation_cpu(mode, entry, kind):
    source = _two_expert_planes(mode)

    def validate():
        if entry == "stack":
            return rr.FragmentStack(**source)
        return rr.validate_planes(mode, tuple(source[name] for name in rr.PAYLOAD_FIELDS[:-1]))

    validate()
    kperm = source["kperm"].clone()
    if kind in ("negative", "upper_bound", "duplicate"):
        kperm[-1, 0] = {"negative": -1, "upper_bound": kperm.shape[1], "duplicate": kperm[-1, 1]}[kind]
    else:
        kperm = {
            "dtype": lambda t: t.int(),
            "noncontiguous": lambda t: t.T.contiguous().T,
            "layout": lambda t: t.to_sparse(),
            "device": lambda t: t.to("meta"),
        }[kind](kperm)
    source["kperm"] = kperm
    with pytest.raises(GrammarError, match="kperm"):
        validate()


def test_regdirect_routed_cu_uses_kernel_assert_not_trap():
    from pathlib import Path

    src = (Path(rr.__file__).resolve().parent / "serving" / "csrc" / "regdirect_routed.cu").read_text()
    assert "__trap()" not in src, "device guards must use CUDA_KERNEL_ASSERT with named messages, not __trap()"
    assert "CUDA_KERNEL_ASSERT(" in src
    rd_decode_pos = src.index("rd_decode(Params p)")
    rd_prefill_pos = src.index("rd_prefill(Params p)")
    forward_pos = src.index("\nvoid forward(")
    decode_body = src[rd_decode_pos:rd_prefill_pos]
    prefill_body = src[rd_prefill_pos:forward_pos]
    for name, body in (("rd_decode", decode_body), ("rd_prefill", prefill_body)):
        assert "CUDA_KERNEL_ASSERT(" in body, f"{name} missing CUDA_KERNEL_ASSERT"
        assert "expert_word0 out of wire bounds" in body, f"{name} missing expert_word0 device assert"
        assert "expert_hist0 out of hist bounds" in body, f"{name} missing expert_hist0 device assert"
