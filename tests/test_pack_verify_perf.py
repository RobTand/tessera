"""Parity and refusal guards for Wave-4 PR 2 pack/unpack/verify fast paths.

Covers (tessera#2472):
- ``kernel_wire.pack_body_uniform_cuda`` & ``wire.pack_body`` uniform CUDA packing
  (span 1, 2, 3; odd/unaligned rows and cols; uint8/int32/int64; negated views;
  out-of-range refusals matching the exact per-column message; skipping ``_bit_cube``
  on span 2 when Triton is installed; Triton-absent fallback).
- ``kernel_wire.unpack_body_cuda`` with list ``rates`` and cross-stream schedule reads.
- ``wire.pack_uniform`` / ``wire.unpack_uniform`` CUDA 4-bit and 8-bit fast paths
  (odd counts, empty tensors, uint8/int8/int16/int32/int64 plus uint16 fallback when
  available, negated views, out-of-range and dirty-slack refusals).
- ``wire.unpack_levels`` zero-width direct-device allocation (avoiding ``np.zeros`` /
  ``np.unpackbits`` while refusing non-zero trailing slack bytes).
- ``wire.require_legal_scale_base`` zero-element fast return on CPU and CUDA.
- ``decode._is_shift_register_code``, ``decode._rate_columns``,
  ``decode._forest_blocks_tensor``, ``decode._replay_span`` uint8 vs int64 parity
  (with and without ``initial_state``), transposed WINDOW ``body_bits`` with RELEASE
  overrides, and cross-stream / ``torch.inference_mode()`` safety.
- ``unit_codec._read_container_artifact`` batch memoization (including altered
  ALPHABET/DESCENDANT forest detection and returned forest-dict mutation isolation)
  and ``linear_encoding.encode_linears_planes`` batched CUDA verification (preserving
  strict unit-order failure precedence and ``torch.equal`` cross-dtype parity).
"""
from __future__ import annotations

import builtins
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from tessera import decode, kernel_wire, lane_planes, linear_encoding, unit_codec, wire
from tessera._encode_tables import EncodedUnit
from tessera.alphabet import AnchorForest, BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.errors import GrammarError
from tessera.manifest import BodyKind, ScalePlaneKind
from tessera.trellis import ConvCode

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
K2 = tuple_grid(E2M1_GRID, 2)


def _cpu_pack_body_reference(values: torch.Tensor, rates: tuple[int, ...], span: int) -> bytes:
    arr = values.detach().resolve_neg().cpu().numpy()
    chunks = [wire._column_to_bits(arr[:, j], rates[j], span) for j in range(len(rates))]
    bits = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    return np.packbits(bits, bitorder="big").tobytes()


def _random_body(rows: int, rates: tuple[int, ...], span: int, seed: int, dtype=torch.int64) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    out = np.zeros((rows, len(rates)), dtype=np.int64)
    for j, rate in enumerate(rates):
        widths = wire.field_widths(rate, span)
        for p in range(rows):
            w = widths[p % span]
            out[p, j] = rng.integers(0, 1 << w) if w else 0
    return torch.from_numpy(out).to(dtype)


@cuda
@pytest.mark.parametrize("rate,span,rows,cols,dtype", [
    (7, 2, 256, 512, torch.uint8),
    (7, 2, 256, 512, torch.int64),
    (7, 2, 26, 37, torch.uint8),
    (5, 3, 27, 19, torch.uint8),
    (3, 1, 17, 23, torch.int32),
    (4, 1, 64, 128, torch.uint8),
    (8, 1, 32, 64, torch.uint8),
    (1, 2, 10, 11, torch.uint8),
])
def test_cuda_uniform_pack_body_matches_cpu_bit_for_bit(rate, span, rows, cols, dtype):
    rates = (rate,) * cols
    body = _random_body(rows, rates, span, seed=rate * 100 + span * 10 + cols, dtype=dtype)
    want = _cpu_pack_body_reference(body, rates, span)
    got = wire.pack_body(body.cuda(), rates, span)
    assert got == want
    unpacked = wire.unpack_body(got, rates, rows, device="cuda", span=span)
    assert torch.equal(unpacked.cpu().long(), body.long())


@cuda
def test_cuda_uniform_pack_body_handles_negated_view():
    rates = (7,) * 16
    body = _random_body(16, rates, 2, seed=71, dtype=torch.int64)
    neg_view = torch._neg_view(-body.cuda())
    assert neg_view.is_neg()
    want = _cpu_pack_body_reference(body, rates, 2)
    assert wire.pack_body(neg_view, rates, 2) == want


@cuda
def test_cuda_uniform_pack_body_skips_bit_cube_on_span2(monkeypatch):
    pytest.importorskip("triton")

    def forbidden(*args, **kwargs):
        raise AssertionError("uniform CUDA span-2 pack_body should not allocate _bit_cube")

    monkeypatch.setattr(wire, "_bit_cube", forbidden)
    rates = (7,) * 64
    body = _random_body(32, rates, 2, seed=77, dtype=torch.uint8)
    want = _cpu_pack_body_reference(body, rates, 2)
    got = wire.pack_body(body.cuda(), rates, 2)
    assert got == want


@cuda
def test_cuda_uniform_pack_body_triton_absent_fallback(monkeypatch):
    real_import = builtins.__import__
    intercepted = []

    def no_triton_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (name == "kernel_wire" and level == 1) or name == "tessera.kernel_wire":
            intercepted.append(name)
            raise ModuleNotFoundError("No module named 'triton'", name="triton")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_triton_import)
    rates = (7,) * 16
    body = _random_body(16, rates, 2, seed=79, dtype=torch.uint8)
    want = _cpu_pack_body_reference(body, rates, 2)
    assert wire.pack_body(body.cuda(), rates, 2) == want
    assert intercepted


@cuda
def test_cuda_uniform_pack_body_direct_refuses_bad_geometry():
    pytest.importorskip("triton")
    bad_rows = torch.zeros((3, 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(GrammarError, match="not a whole number of span-2 super-symbols"):
        kernel_wire.pack_body_uniform_cuda(bad_rows, 1, 2)
    with pytest.raises(GrammarError, match="requires a CUDA tensor"):
        kernel_wire.pack_body_uniform_cuda(torch.zeros((2, 2), dtype=torch.uint8), 4, 2)
    with pytest.raises(GrammarError, match="requires a 2D tensor"):
        kernel_wire.pack_body_uniform_cuda(torch.zeros((4,), dtype=torch.uint8, device="cuda"), 4, 2)
    with pytest.raises(GrammarError, match="not a whole number of span-0 super-symbols"):
        kernel_wire.pack_body_uniform_cuda(torch.zeros((2, 2), dtype=torch.uint8, device="cuda"), 4, 0)
    with pytest.raises(GrammarError, match="max field width <= 8"):
        kernel_wire.pack_body_uniform_cuda(torch.zeros((2, 2), dtype=torch.uint8, device="cuda"), 8, 2)
    assert kernel_wire.pack_body_uniform_cuda(torch.empty((0, 4), dtype=torch.uint8, device="cuda"), 7, 2) == b""


@cuda
def test_cuda_unpack_body_accepts_list_rates_and_cross_stream_schedule():
    pytest.importorskip("triton")
    kernel_wire._unpack_schedule_entry.cache_clear()
    rates_list = [7] * 32
    body = _random_body(16, tuple(rates_list), 2, seed=83, dtype=torch.uint8)
    packed = wire.pack_body(body.cuda(), tuple(rates_list), 2)
    # Queue work on s1 before schedule creation so s2 observes an incomplete
    # producer event, then evict the cache entry while s2 still consumes it.
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    busy_a = torch.randn((512, 512), device="cuda")
    busy_b = torch.randn((512, 512), device="cuda")
    with torch.cuda.stream(s1):
        _ = busy_a @ busy_b
        sched_s1 = kernel_wire._unpack_schedule(rates_list, 16, 2, torch.device("cuda"))
    with torch.cuda.stream(s2):
        sched_s2 = kernel_wire._unpack_schedule(rates_list, 16, 2, torch.device("cuda"))
        _ = busy_a @ busy_b
        out2 = kernel_wire.unpack_body_cuda(packed, rates_list, 16, torch.device("cuda"), span=2)
        s2_sum = sched_s2.sum()
    assert sched_s2.data_ptr() == sched_s1.data_ptr()
    # Evict cached tensor while s2 work is still in flight; record_stream must
    # keep the storage alive until s2 finishes.
    del sched_s1, sched_s2
    kernel_wire._unpack_schedule_entry.cache_clear()
    with torch.cuda.stream(s1):
        clobber = torch.full((2, 32), -999, dtype=torch.int64, device="cuda")
        _ = clobber + 1
    torch.cuda.synchronize()
    expected_sum = sum(7 for _ in range(32)) + sum((2 * 7 + 1) * 8 * c for c in range(32))
    assert int(s2_sum.item()) == expected_sum
    assert torch.equal(out2.cpu().long(), body.long())


@cuda
def test_cuda_uniform_pack_body_refuses_out_of_range_with_exact_message():
    rates = (7,) * 8
    body = _random_body(16, rates, 2, seed=91, dtype=torch.int64)
    body[4, 5] = 128  # position 0 of super-symbol has width 7 (< 128)
    with pytest.raises(GrammarError) as cpu_err:
        wire.pack_body(body, rates, 2)
    with pytest.raises(GrammarError) as gpu_err:
        wire.pack_body(body.cuda(), rates, 2)
    assert str(gpu_err.value) == str(cpu_err.value)

    neg = _random_body(16, rates, 2, seed=92, dtype=torch.int64)
    neg[7, 2] = -1
    with pytest.raises(GrammarError) as cpu_neg:
        wire.pack_body(neg, rates, 2)
    with pytest.raises(GrammarError) as gpu_neg:
        wire.pack_body(neg.cuda(), rates, 2)
    assert str(gpu_neg.value) == str(cpu_neg.value)


@cuda
@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("count", [0, 1, 2, 3, 17, 1024])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
def test_cuda_pack_and_unpack_uniform_match_cpu(width, count, dtype):
    rng = np.random.default_rng(width * 1000 + count)
    upper = min(1 << width, 128) if dtype == torch.int8 else (1 << width)
    values = torch.from_numpy(rng.integers(0, upper, size=count)).to(dtype)
    want_bytes = wire.pack_uniform(values, width)
    got_bytes = wire.pack_uniform(values.cuda(), width)
    assert got_bytes == want_bytes
    want_vals = wire.unpack_uniform(want_bytes, count, width, device="cpu")
    got_vals = wire.unpack_uniform(got_bytes, count, width, device="cuda")
    assert got_vals.is_cuda and got_vals.dtype == torch.int64
    assert torch.equal(got_vals.cpu(), want_vals)


@cuda
def test_cuda_pack_uniform_negated_view_and_uint16_fallback():
    vals = torch.tensor([0, 3, 7, 15, 1], dtype=torch.int64, device="cuda")
    neg_view = torch._neg_view(-vals)
    assert neg_view.is_neg()
    assert wire.pack_uniform(neg_view, 4) == wire.pack_uniform(vals.cpu(), 4)
    assert wire.pack_uniform(neg_view, 8) == wire.pack_uniform(vals.cpu(), 8)
    uint16 = getattr(torch, "uint16", None)
    if uint16 is not None:
        u16_ok = torch.tensor([0, 5, 255], dtype=uint16, device="cuda")
        assert wire.pack_uniform(u16_ok, 8) == wire.pack_uniform(u16_ok.cpu(), 8)
        u16_bad = torch.tensor([0, 256], dtype=uint16, device="cuda")
        with pytest.raises(GrammarError, match="value out of range for a 8-bit field"):
            wire.pack_uniform(u16_bad, 8)


@cuda
@pytest.mark.parametrize("width,dtype,bad", [
    (4, torch.uint8, 16),
    (4, torch.int8, -1),
    (4, torch.int8, 16),
    (4, torch.int64, 16),
    (4, torch.int64, -1),
    (8, torch.int8, -1),
    (8, torch.int16, 256),
    (8, torch.int64, 256),
    (8, torch.int64, -1),
])
def test_cuda_pack_uniform_refuses_out_of_range(width, dtype, bad):
    values = torch.tensor([0, 1, bad], dtype=dtype, device="cuda")
    with pytest.raises(GrammarError, match=f"value out of range for a {width}-bit field"):
        wire.pack_uniform(values, width)


@cuda
def test_cuda_unpack_uniform_refuses_dirty_slack():
    with pytest.raises(GrammarError, match="non-zero pad bits"):
        wire.unpack_uniform(b"\x01", 1, 4, device="cuda")
    with pytest.raises(GrammarError, match="non-zero pad bits"):
        wire.unpack_uniform(b"\xab\x3f", 3, 4, device="cuda")


def test_require_legal_scale_base_empty_fast_return():
    wire.require_legal_scale_base(torch.empty(0, dtype=torch.uint8), "empty-cpu")
    if torch.cuda.is_available():
        wire.require_legal_scale_base(torch.empty(0, dtype=torch.uint8, device="cuda"), "empty-cuda")


@cuda
def test_unpack_levels_zero_width_avoids_host_alloc_and_keeps_slack_refusal(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unpack_levels zero-width should not call np.zeros or np.unpackbits")

    monkeypatch.setattr(wire.np, "zeros", forbidden)
    monkeypatch.setattr(wire.np, "unpackbits", forbidden)
    got = wire.unpack_levels(b"", (0,) * 64, 32, device="cuda")
    assert got.is_cuda and got.shape == (32, 64) and got.dtype == torch.int64
    assert not bool(got.any())

    with pytest.raises(GrammarError, match="non-zero pad bits"):
        wire.unpack_levels(b"\x01", (0,) * 64, 32, device="cuda")


def test_decode_rate_columns_and_shift_register_detection():
    uniform = decode._rate_columns((7,) * 16, "cpu")
    assert uniform == ((7, slice(None)),)
    strided = decode._rate_columns((3, 4) * 8, "cpu")
    assert strided == ((3, slice(0, 16, 2)), (4, slice(1, 17, 2)))
    irregular = decode._rate_columns((3, 4, 4, 3, 5), "cpu")
    assert [r for r, _ in irregular] == [3, 4, 5]
    assert irregular[0][1] == slice(0, 6, 3)
    assert irregular[1][1] == slice(1, 3, 1)
    assert irregular[2][1] == slice(4, 5, 1)
    non_arith = decode._rate_columns((3, 4, 3, 3, 4), "cpu")
    assert isinstance(non_arith[0][1], torch.Tensor)
    assert non_arith[0][1].tolist() == [0, 2, 3]
    assert decode._is_shift_register_code(ConvCode(memory=6))

    @dataclass(frozen=True)
    class _NonShiftCode:
        memory: int = 2
        states: int = 4

        def step(self, state: int, bit: int) -> tuple[int, int]:
            return (0, 0)

    assert not decode._is_shift_register_code(_NonShiftCode())


@pytest.mark.parametrize("span,rate", [(2, 7), (3, 5)])
@pytest.mark.parametrize("with_init", [False, True])
def test_replay_span_uint8_matches_int64(span, rate, with_init):
    code = ConvCode(memory=6)
    cols = 12
    steps = span * 6
    body_u8 = _random_body(steps, (rate,) * cols, span, seed=span * 100 + rate, dtype=torch.uint8)
    body_i64 = body_u8.long()
    g = torch.Generator().manual_seed(99)
    w = torch.randn(32, 32, generator=g) * 0.05
    enc = linear_encoding.encode_linears_planes(
        [w], stamp=lambda: None, grid=K2, q256=896, names=["r"], scale_refit=0, verify=False,
    )
    meta = unit_codec._metadata_from_container(unit_codec.parse(enc[0][0].blob), "cpu")
    forest = next(iter(meta.forests.values()))
    subsets, table_next, table_sub = decode._replay_tables(forest, code, "cpu")
    init = torch.arange(cols, dtype=torch.long) % code.states if with_init else None

    for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        s_dev, _, ts_dev = decode._replay_tables(forest, code, dev)
        init_dev = None if init is None else init.to(dev)
        out_u8 = decode._replay_span(
            body_u8.to(dev), s_dev, ts_dev, code.memory, span, init=init_dev,
        )
        out_i64 = decode._replay_span(
            body_i64.to(dev), s_dev, ts_dev, code.memory, span, init=init_dev,
        )
        assert torch.equal(out_u8, out_i64)


def test_window_decode_with_transposed_body_preserves_release_overrides():
    grid = E4M3_GRID
    rows, cols = 8, 6
    rng = np.random.default_rng(123)
    body_contig = torch.from_numpy(rng.integers(0, 16, size=(rows, cols))).to(torch.uint8)
    body_transposed = body_contig.t().contiguous().t()
    assert not body_transposed.is_contiguous()
    table = torch.arange(16, dtype=torch.int64) % grid.size
    rel_idx = torch.tensor([0, 7, rows * cols - 1], dtype=torch.int64)
    rel_code = torch.tensor([grid.size - 1, grid.size - 2, grid.size - 3], dtype=torch.int64)

    def make_unit(body_bits):
        return EncodedUnit(
            rates=(4,) * cols,
            anchors=torch.zeros(rows, cols, dtype=torch.int64),
            codes=torch.zeros(rows, cols, dtype=torch.int64),
            body_bits=body_bits,
            completion_bits=torch.zeros(rows, cols, dtype=torch.int64),
            scale_base=torch.zeros(0, dtype=torch.uint8),
            scale_refine=torch.zeros(0, dtype=torch.uint8),
            release_index=rel_idx,
            release_code=rel_code,
            sse=0.0,
            body=BodyKind.WINDOW,
            window_bits=4,
            window_codes=table.to(torch.uint8),
        )

    got_contig = decode.decode_codes_mixed(make_unit(body_contig), grid, ConvCode(memory=6))
    got_transposed = decode.decode_codes_mixed(make_unit(body_transposed), grid, ConvCode(memory=6))
    assert torch.equal(got_transposed, got_contig)
    assert got_transposed.reshape(-1)[rel_idx].tolist() == rel_code.tolist()


@cuda
def test_decode_caches_safe_under_inference_mode_and_cross_stream():
    decode._rate_columns_entry.cache_clear()
    decode._forest_blocks_entry.cache_clear()
    g = torch.Generator(device="cpu").manual_seed(42)
    ws = [(torch.randn(64, 64, generator=g) * 0.05).cuda() for _ in range(2)]
    with torch.inference_mode():
        out_inf = linear_encoding.encode_linears_planes(
            ws, stamp=lambda: None, grid=K2, q256=896, names=["a", "b"],
            scale_refit=0, verify=True,
        )
    meta = unit_codec._metadata_from_container(unit_codec.parse(out_inf[0][0].blob), "cpu")
    forest = next(iter(meta.forests.values()))

    # Irregular schedule creates CUDA int64 index tensors inside _rate_columns,
    # _forest_blocks_tensor caches CUDA block tables, and _replay_tables_ready
    # caches CUDA trellis tables. Populate all three behind pending work on s1,
    # consume on s2 with NO intervening host sync, evict all three caches, and
    # allocate on s1 before synchronizing to exercise wait_event + record_stream.
    irregular_rates = (3, 4, 3, 3, 4) * 16
    want_r3 = [i for i, r in enumerate(irregular_rates) if r == 3]
    want_blocks = torch.tensor(forest.blocks, dtype=torch.uint8)
    code = ConvCode(memory=6)
    _, want_next, want_sub = decode._replay_tables(forest, code, "cpu")
    decode._rate_columns_entry.cache_clear()
    decode._forest_blocks_entry.cache_clear()
    decode._replay_tables.cache_clear()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    busy_a = torch.randn((512, 512), device="cuda")
    busy_b = torch.randn((512, 512), device="cuda")
    with torch.cuda.stream(s1):
        _ = busy_a @ busy_b
        g1 = decode._rate_columns(irregular_rates, "cuda")
        b1 = decode._forest_blocks_tensor(forest, "cuda", torch.uint8)
        r1 = decode._replay_tables_ready(forest, code, "cuda")
    with torch.cuda.stream(s2):
        g2 = decode._rate_columns(irregular_rates, "cuda")
        b2 = decode._forest_blocks_tensor(forest, "cuda", torch.uint8)
        r2 = decode._replay_tables_ready(forest, code, "cuda")
        _ = busy_a @ busy_b
        s2_idx = g2[0][1].clone()
        s2_blk = b2.clone()
        s2_next = r2[1].clone()
        s2_sub = r2[2].clone()
    assert isinstance(g2[0][1], torch.Tensor) and g2[0][1].data_ptr() == g1[0][1].data_ptr()
    assert b2.data_ptr() == b1.data_ptr()
    assert r2[2].data_ptr() == r1[2].data_ptr()
    del g1, g2, b1, b2, r1, r2
    decode._rate_columns_entry.cache_clear()
    decode._forest_blocks_entry.cache_clear()
    decode._replay_tables.cache_clear()
    with torch.cuda.stream(s1):
        clobber_idx = torch.full((len(want_r3),), -77, dtype=torch.int64, device="cuda")
        clobber_blk = torch.full(want_blocks.shape, 255, dtype=torch.uint8, device="cuda")
        clobber_sub = torch.full(want_sub.shape, -33, dtype=torch.int64, device="cuda")
        _ = clobber_idx + 1
        _ = clobber_blk ^ 1
        _ = clobber_sub + 1
    torch.cuda.synchronize()
    assert s2_idx.cpu().tolist() == want_r3
    assert torch.equal(s2_blk.cpu(), want_blocks)
    assert torch.equal(s2_next.cpu(), want_next)
    assert torch.equal(s2_sub.cpu(), want_sub)
    with torch.cuda.stream(s2):
        out_s2 = linear_encoding.encode_linears_planes(
            ws, stamp=lambda: None, grid=K2, q256=896, names=["a", "b"],
            scale_refit=0, verify=True,
        )
    torch.cuda.synchronize()
    for (e0, _, _), (e1, _, _) in zip(out_inf, out_s2):
        assert e0.blob == e1.blob


@cuda
def test_cached_cuda_helpers_enforce_wait_event_and_record_stream(monkeypatch):
    """Deterministically prove wait_event + record_stream across all four CUDA caches."""
    pytest.importorskip("triton")
    dev = torch.device("cuda", torch.cuda.current_device())
    dev_str = str(dev)
    g = torch.Generator().manual_seed(97)
    enc = linear_encoding.encode_linears_planes(
        [torch.randn(32, 32, generator=g) * 0.05], stamp=lambda: None, grid=K2, q256=896, names=["r"],
        scale_refit=0, verify=False,
    )
    meta = unit_codec._metadata_from_container(unit_codec.parse(enc[0][0].blob), "cpu")
    forest = next(iter(meta.forests.values()))
    code = ConvCode(memory=6)
    rates_list = [7] * 16
    irregular_rates = (3, 4, 3, 3, 4) * 16
    body_cuda = _random_body(16, tuple(rates_list), 2, seed=97, dtype=torch.uint8).to(dev)

    kernel_wire._unpack_schedule_entry.cache_clear()
    decode._rate_columns_entry.cache_clear()
    decode._forest_blocks_entry.cache_clear()
    decode._replay_tables.cache_clear()

    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    waited: list[tuple[int, int]] = []
    recorded: list[tuple[int, int]] = []
    orig_wait = torch.cuda.Stream.wait_event
    orig_record_stream = torch.Tensor.record_stream

    def spy_wait(self, event):
        waited.append((self.cuda_stream, id(event)))
        return orig_wait(self, event)

    def spy_record_stream(self, stream):
        recorded.append((self.data_ptr(), stream.cuda_stream))
        return orig_record_stream(self, stream)

    # Populate all four caches on s1 first.
    with torch.cuda.stream(s1):
        sched1 = kernel_wire._unpack_schedule(rates_list, 16, 2, dev)
        groups1 = decode._rate_columns(irregular_rates, dev)
        blocks1 = decode._forest_blocks_tensor(forest, dev, torch.uint8)
        tables1 = decode._replay_tables_ready(forest, code, dev)

    _, ev_sched = kernel_wire._unpack_schedule_entry(tuple(rates_list), 16, 2, dev_str)
    _, ev_rates = decode._rate_columns_entry(irregular_rates, dev_str)
    _, ev_blocks = decode._forest_blocks_entry(forest, dev_str, torch.uint8)
    with decode._replay_resident_lock:
        ev_replay = decode._replay_table_ready[id(tables1[2])][1]
    assert all(isinstance(ev, torch.cuda.Event) for ev in (ev_sched, ev_rates, ev_blocks, ev_replay))

    # Drive query() -> False deterministically so consumer s2 must wait_event
    # and record_stream on every cached tensor regardless of GPU completion timing.
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", spy_wait)
    monkeypatch.setattr(torch.Tensor, "record_stream", spy_record_stream)

    with torch.cuda.stream(s2):
        sched2 = kernel_wire._unpack_schedule(rates_list, 16, 2, dev)
        groups2 = decode._rate_columns(irregular_rates, dev)
        blocks2 = decode._forest_blocks_tensor(forest, dev, torch.uint8)
        anchors_s2 = decode.replay_body(body_cuda, forest, code, span=2)
    # Also exercise a serving CUDA consumer (lane_planes.build_subset_values)
    # on a third stream s3 so serving table reads independently prove wait_event
    # and record_stream tracking.
    s3 = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s3):
        subset_vals_s3 = lane_planes.build_subset_values(forest, code, dev)
    torch.cuda.synchronize()

    assert sched2.data_ptr() == sched1.data_ptr()
    assert blocks2.data_ptr() == blocks1.data_ptr()
    assert anchors_s2.shape == body_cuda.shape
    assert subset_vals_s3.numel() == len(forest.blocks) * K2.arity
    for ev in (ev_sched, ev_rates, ev_blocks, ev_replay):
        assert (s2.cuda_stream, id(ev)) in waited, f"missing wait_event on s2 for {ev}"
    assert (s3.cuda_stream, id(ev_replay)) in waited, f"missing wait_event on s3 for serving consumer {ev_replay}"
    expected_ptrs = {
        sched1.data_ptr(),
        blocks1.data_ptr(),
        *(sel.data_ptr() for _, sel in groups1 if isinstance(sel, torch.Tensor)),
        *(t.data_ptr() for t in tables1),
    }
    recorded_s2 = {ptr for ptr, sid in recorded if sid == s2.cuda_stream}
    assert expected_ptrs <= recorded_s2, f"missing record_stream on s2: {expected_ptrs - recorded_s2}"
    recorded_s3 = {ptr for ptr, sid in recorded if sid == s3.cuda_stream}
    replay_ptrs = {t.data_ptr() for t in tables1}
    assert replay_ptrs <= recorded_s3, f"missing record_stream on s3 for serving consumer: {replay_ptrs - recorded_s3}"


@cuda
def test_batched_cuda_verify_preserves_unit_order_over_later_prepare_error(monkeypatch):
    g = torch.Generator(device="cpu").manual_seed(55)
    ws = [(torch.randn(64, 64, generator=g) * 0.05).cuda() for _ in range(3)]
    real_prepare = linear_encoding.prepare_unit
    real_decode = linear_encoding._read_container_artifact

    def failing_prepare(unit, unit_id, *args, **kwargs):
        if unit_id == "u1":
            raise RuntimeError("unit 1 prepare boom")
        return real_prepare(unit, unit_id, *args, **kwargs)

    def corrupted_decode(art, device="cpu", memo=None):
        return real_decode(art, device=device, memo=memo) + 1.0

    monkeypatch.setattr(linear_encoding, "prepare_unit", failing_prepare)
    monkeypatch.setattr(linear_encoding, "_read_container_artifact", corrupted_decode)

    with pytest.raises(GrammarError, match="u0: the bytes do not decode"):
        linear_encoding.encode_linears_planes(
            ws, stamp=lambda: None, grid=K2, q256=896,
            names=["u0", "u1", "u2"], verify=True, scale_refit=0,
        )


@cuda
def test_batched_cuda_verify_matches_torch_equal_across_dtypes(monkeypatch):
    g = torch.Generator(device="cpu").manual_seed(57)
    ws = [(torch.randn(64, 64, generator=g) * 0.05).to(device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    real_decode = linear_encoding._read_container_artifact

    def fp64_equal_decode(art, device="cpu", memo=None):
        # Exact widening: ``torch.equal`` accepts equal values across dtypes,
        # so multi-unit CUDA verify must match that exact contract.
        return real_decode(art, device=device, memo=memo).to(torch.float64)

    monkeypatch.setattr(linear_encoding, "_read_container_artifact", fp64_equal_decode)
    out = linear_encoding.encode_linears_planes(
        ws, stamp=lambda: None, grid=K2, q256=896,
        names=["u0", "u1"], verify=True, scale_refit=0,
    )
    assert len(out) == 2

    def fp64_mismatch_decode(art, device="cpu", memo=None):
        return (real_decode(art, device=device, memo=memo) + 1.0).to(torch.float64)

    monkeypatch.setattr(linear_encoding, "_read_container_artifact", fp64_mismatch_decode)
    with pytest.raises(GrammarError, match="u0: the bytes do not decode"):
        linear_encoding.encode_linears_planes(
            ws, stamp=lambda: None, grid=K2, q256=896,
            names=["u0", "u1"], verify=True, scale_refit=0,
        )


def test_read_container_artifact_memo_reuses_isolates_and_detects_forest_mismatch():
    g = torch.Generator().manual_seed(61)
    ws = [torch.randn(32, 32, generator=g) * 0.05 for _ in range(2)]
    out = linear_encoding.encode_linears_planes(
        ws, stamp=lambda: None, grid=K2, q256=896,
        names=["m0", "m1"], verify=True, scale_refit=0,
    )
    memo: dict = {}
    art0 = unit_codec.parse(out[0][0].blob)
    art1 = unit_codec.parse(out[1][0].blob)
    meta0 = unit_codec._metadata_from_container(art0, "cpu", memo=memo)
    # Mutating the returned forests dict must not corrupt the memo entry.
    meta0.forests.clear()
    meta0_again = unit_codec._metadata_from_container(art0, "cpu", memo=memo)
    assert meta0_again.forests, "memoized forests must be isolated from caller mutation"

    rec0 = unit_codec._read_container_artifact(art0, "cpu", memo=memo)
    rec1 = unit_codec._read_container_artifact(art1, "cpu", memo=memo)
    assert "__tcq_profile" in memo and "__forest_planes" in memo
    assert len(memo["__forest_planes"]) == 1
    assert torch.equal(rec0, unit_codec.read_unit_artifact(out[0][0].blob, "cpu"))
    assert torch.equal(rec1, unit_codec.read_unit_artifact(out[1][0].blob, "cpu"))

    # A second valid artifact with the same (rates, grid) but altered
    # ALPHABET/DESCENDANT planes must miss the forest cache and decode to the
    # altered forest rather than silently reusing unit 0's cached forest.
    parsed1 = unit_codec.parse_unit_artifact(out[1][0].blob, "cpu")
    alt_forests = {
        rate: AnchorForest(rate=f.rate, blocks=f.blocks[::-1], grid=f.grid)
        for rate, f in parsed1.forests.items()
    }
    _, _, alt_blob = unit_codec.serialize_unit(
        parsed1.unit, "m1-alt", alt_forests, 896 * K2.arity, code=parsed1.code, stamp=lambda: None,
    )
    rec_alt_memo = unit_codec._read_container_artifact(unit_codec.parse(alt_blob), "cpu", memo=memo)
    rec_alt_direct = unit_codec.read_unit_artifact(alt_blob, "cpu")
    assert len(memo["__forest_planes"]) == 2
    assert torch.equal(rec_alt_memo, rec_alt_direct)
    assert not torch.equal(rec_alt_memo, rec1)

    # Also verify WINDOW grid memo path (E4M3).
    out_w = linear_encoding.encode_linears_planes(
        ws, stamp=lambda: None, grid=E4M3_GRID, q256=1024,
        names=["w0", "w1"], verify=True, scale_refit=0,
    )
    wmemo: dict = {}
    w0 = unit_codec._read_container_artifact(unit_codec.parse(out_w[0][0].blob), "cpu", memo=wmemo)
    w1 = unit_codec._read_container_artifact(unit_codec.parse(out_w[1][0].blob), "cpu", memo=wmemo)
    assert "__window_grid" in wmemo
    assert torch.equal(w0, unit_codec.read_unit_artifact(out_w[0][0].blob, "cpu"))
    assert torch.equal(w1, unit_codec.read_unit_artifact(out_w[1][0].blob, "cpu"))


def test_verify_uploads_each_distinct_window_alphabet_once(monkeypatch):
    import sys

    opts = dict(grid=E4M3_GRID, q256=768, window_bits=6, stamp=lambda: None, scale_refit=0)
    w = torch.randn(7, 32, generator=torch.Generator().manual_seed(11))
    # Changing the seed changes the actual ALPHABET bytes.
    units = [linear_encoding.encode_linear_planes(w, window_seed=seed, **opts)[0]
             for seed in (0, 7)]
    arts = [unit_codec.parse(u.blob) for u in units]
    direct = [unit_codec.read_unit_artifact(u.blob) for u in units]
    assert not torch.equal(*direct)
    transfers = []
    transfer = torch.Tensor.to

    def counted(t, *args, **kwargs):
        if t.numel() == 64 and sys._getframe(1).f_code.co_name in ("_window_unit", "_decode_window_table"):
            transfers.append(t.shape)
        return transfer(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", counted)
    memo = {}
    for i in [0] * 8 + [1] * 8:
        assert torch.equal(unit_codec._read_container_artifact(arts[i], memo=memo), direct[i])
    assert len(transfers) == 2, len(transfers)


@pytest.mark.parametrize("grid,plane", [(E4M3_GRID, ScalePlaneKind.MX), (K2, ScalePlaneKind.LUT)],
                         ids=["mx", "lut"])
def test_verify_reuses_window_and_scale_wire_checks(monkeypatch, grid, plane):
    import sys
    from tessera.errors import ScaleCodecError

    opts = dict(stamp=lambda: None, grid=grid, q256=768, window_bits=6,
                scale_plane=plane, verify=True, scale_refit=0)
    weights = [torch.randn(8, 32, generator=torch.Generator().manual_seed(i)) for i in range(8)]
    singles = [linear_encoding.encode_linear_planes(w, **opts) for w in weights]
    _, unit, forests = singles[0]
    with monkeypatch.context() as patch:
        patch.setattr(unit, "window_codes", torch.full_like(unit.window_codes.long(), grid.size))
        with pytest.raises(GrammarError, match="window table names code"):
            decode.reconstruct_unit(unit, forests, ConvCode())
    with monkeypatch.context() as patch:
        if plane is ScalePlaneKind.MX:
            patch.setattr(unit, "scale_base", torch.full_like(unit.scale_base, 255))
            error, message = ScaleCodecError, "reserved E8M0 NaN word"
        else:
            patch.setattr(unit, "scale_refine", torch.full_like(unit.scale_refine, unit.scale_lut.numel()))
            error, message = GrammarError, "addresses past the"
        with pytest.raises(error, match=message):
            decode.reconstruct_unit(unit, forests, ConvCode())

    reads = [0, 0]
    to_int, to_bool = torch.Tensor.__int__, torch.Tensor.__bool__

    def read_max(t):
        name = sys._getframe(1).f_code.co_name
        if name == "_decode_window":
            reads[0] += 1
        elif name == "scales_from_lut":
            reads[1] += 1
        return to_int(t)

    def read_reserved(t):
        frame = sys._getframe(1)
        if frame.f_code.co_name == "require_legal_scale_base" and frame.f_locals["where"] == "MX SCALE_BASE plane":
            reads[1] += 1
        return to_bool(t)

    monkeypatch.setattr(torch.Tensor, "__int__", read_max)
    monkeypatch.setattr(torch.Tensor, "__bool__", read_reserved)
    observed = {}
    for size in (1, 8):
        reads[:] = [0, 0]
        batch = linear_encoding.encode_linears_planes(weights[:size], **opts)
        assert [e.blob for e, _, _ in batch] == [e.blob for e, _, _ in singles[:size]]
        observed[size] = tuple(reads)
    assert observed == {1: (0, 0), 8: (0, 0)}


@pytest.mark.parametrize("grid", [E4M3_GRID, BF16_GRID], ids=["byte", "wide"])
def test_verify_gathers_compact_window_codes(monkeypatch, grid):
    reconstruct = linear_encoding._weights_from_codes
    seen = []

    def check(unit, grid, codes, scale):
        seen.append(codes.dtype)
        assert torch.equal(codes, unit.codes)
        return reconstruct(unit, grid, codes, scale)

    monkeypatch.setattr(linear_encoding, "_weights_from_codes", check)
    weight = torch.randn(8, 32, generator=torch.Generator().manual_seed(34))
    linear_encoding.encode_linear_planes(weight, grid=grid, stamp=lambda: None, q256=768,
                                         window_bits=6, scale_refit=0, verify=True)
    assert seen == [torch.uint8 if grid.size <= 256 else torch.int32]


def test_cpu_verify_shares_the_batch_memo_on_framing_workers(monkeypatch):
    import threading

    caller = threading.get_ident()
    monkeypatch.setattr(linear_encoding.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    decode_artifact = linear_encoding._read_container_artifact
    window_table = unit_codec._window_table
    calls, tables = [], []
    overlap = threading.Barrier(2, timeout=60)

    def checked_table(*args):
        table = window_table(*args)
        tables.append(table)
        return table

    def record(art, device, memo):
        assert threading.get_ident() != caller
        calls.append(memo)
        overlap.wait()
        return decode_artifact(art, device=device, memo=memo).double()

    monkeypatch.setattr(unit_codec, "_window_table", checked_table)
    monkeypatch.setattr(linear_encoding, "_read_container_artifact", record)
    weights = torch.randn(4, 8, 32, generator=torch.Generator().manual_seed(35))
    opts = dict(grid=K2, stamp=lambda: None, q256=768, window_bits=6,
                scale_plane=ScalePlaneKind.LUT, scale_refit=0)
    unverified = linear_encoding.encode_linears_planes(weights, verify=False, **opts)
    assert not calls
    for _ in range(2):
        verified = linear_encoding.encode_linears_planes(weights, verify=True, **opts)
        assert [e.blob for e, _, _ in verified] == [e.blob for e, _, _ in unverified]
    assert len(calls) == 2 * len(weights)
    assert len(tables) == 2
    assert calls[0] is not calls[-1]
    for batch in (calls[:4], calls[4:]):
        assert all(memo is batch[0] for memo in batch)
