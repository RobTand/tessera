"""Compare the Rust BODY and window engines with independent CPU oracles."""

import contextlib
import os
import signal
import subprocess
import sys

import pytest
import torch

from _wire_reference import reference_engines as _reference, reference_window_codes
from _wire_rs_fixtures import calls, served  # noqa: F401
from tessera import native_wire


# -- BODY unpack and pack, window replay: the engines against the reference --


def _random_body(rng, rates, span, rows):
    """A ``(rows, cols)`` uint8 plane whose every value fits its field."""
    widths = torch.tensor([[r + (p > 0) if r else 0 for p in range(span)] for r in rates]).T
    width = widths[torch.arange(rows) % span]
    return (torch.randint(0, 1 << 9, (rows, len(rates)), generator=rng) & ((1 << width) - 1)).to(torch.uint8)


#: Rates, span and rows: mixed and zero rates, a span the TCQ body uses, rows
#: that are not a whole number of eight super-symbols, and unaligned cursors.
_BODY_CASES = [
    ((4,) * 33, 1, 64),
    ((3, 4, 0, 4, 3, 8, 1, 0), 1, 37),
    ((5, 6) * 50, 1, 129),
    ((2, 3, 1, 7, 1), 2, 22),
    ((3, 3, 4, 2, 5, 6, 1), 3, 63),
    ((0, 0, 0), 1, 8),
    # More than one 64-column pack task, the second starting mid-byte (bit 4).
    (tuple(i * 7 % 9 for i in range(130)), 1, 37),
]


@pytest.mark.parametrize("rates, span, rows", _BODY_CASES)
def test_body_pack_and_unpack_match_the_reference(served, rates, span, rows):
    from tessera.wire import pack_body, unpack_body

    rng = torch.Generator().manual_seed(rows * 131 + span)
    body = _random_body(rng, rates, span, rows)
    with _reference():
        plane = pack_body(body, rates, span)
        want = unpack_body(plane, rates, rows, "cpu", span)
    assert torch.equal(want, body)
    assert pack_body(body, rates, span) == plane
    assert pack_body(body.long(), rates, span) == plane
    got = unpack_body(plane, rates, rows, "cpu", span)
    assert got.dtype == want.dtype and got.is_contiguous() and torch.equal(got, want)
    assert served == calls(twr_pack_body_u8=1, twr_pack_body_i64=1, twr_unpack_body=1)


@pytest.mark.parametrize("rates, span, rows", [((9, 12, 3, 20, 31), 1, 21), ((9, 4, 15, 30), 2, 18)])
def test_wide_fields_pack_like_the_reference(served, rates, span, rows):
    """Fields wider than a byte: the engine packs them from int64; the unpack stays Python."""
    from tessera.wire import pack_body, unpack_body

    rng = torch.Generator().manual_seed(rows + span)
    width = torch.tensor([[r + (p > 0) for p in range(span)] for r in rates]).T[torch.arange(rows) % span]
    body = torch.randint(0, 1 << 62, (rows, len(rates)), generator=rng) & ((1 << width) - 1)
    with _reference():
        plane = pack_body(body, rates, span)
        assert torch.equal(unpack_body(plane, rates, rows, "cpu", span).long(), body)
    assert pack_body(body, rates, span) == plane
    assert served == calls(twr_pack_body_i64=1)


def test_a_zero_rate_above_span_one_is_refused_before_any_engine(served):
    """tessera#2663: ``pack_body`` wrote a zero-rate column's labels and
    ``unpack_body`` read none; both now refuse it, so no engine is reached."""
    from tessera.errors import GrammarError
    from tessera.wire import pack_body, unpack_body

    rates, span, rows = (2, 0, 3), 2, 6
    body = _random_body(torch.Generator().manual_seed(11), rates, span, rows)
    with pytest.raises(GrammarError, match="zero-rate column"):
        pack_body(body, rates, span)
    with pytest.raises(GrammarError, match="zero-rate column"):
        unpack_body(bytes(16), rates, rows, "cpu", span)
    assert served == calls()


@pytest.mark.parametrize("value, message", [(16, "value out of range for a 4-bit field"),
                                            (-1, "value out of range for a 4-bit field")])
def test_a_body_value_that_does_not_fit_raises_the_reference_message(served, value, message):
    from tessera.errors import GrammarError
    from tessera.wire import pack_body

    body = torch.zeros(8, 3, dtype=torch.int64)
    body[5, 1] = value
    with pytest.raises(GrammarError, match=message):
        pack_body(body, (4, 4, 4))
    assert served == calls()


def _window_unit(rng, rates, window_bits, rows, start, dtype=torch.uint8):
    from types import SimpleNamespace

    body = torch.stack([torch.randint(0, 1 << r, (rows,), generator=rng) for r in rates], 1).to(dtype)
    return SimpleNamespace(body_bits=body, rates=rates, window_bits=window_bits,
                           initial_state=start)


@pytest.mark.parametrize("rates, window_bits, rows", [
    ((4,) * 40, 12, 300), ((3, 4, 3, 5, 8, 1), 8, 257), ((6, 5) * 20, 14, 513), ((1, 2), 3, 9)])
@pytest.mark.parametrize("with_start", [False, True])
@pytest.mark.parametrize("code_dtype", [torch.uint8, torch.int32])
def test_window_codes_match_the_reference(served, rates, window_bits, rows, with_start, code_dtype):
    from tessera.decode import _replay_window_codes

    rng = torch.Generator().manual_seed(window_bits * 1000 + rows)
    start = torch.randint(0, 1 << window_bits, (len(rates),), generator=rng) if with_start else None
    unit = _window_unit(rng, rates, window_bits, rows, start)
    table = torch.randint(0, 200, (1 << window_bits,), generator=rng)
    with _reference():
        want = _replay_window_codes(unit, table, code_dtype)
    got = _replay_window_codes(unit, table, code_dtype)
    assert got.dtype == want.dtype == code_dtype and torch.equal(got, want)
    symbol = "twr_window_codes_u8" if code_dtype is torch.uint8 else "twr_window_codes_i32"
    assert served == calls(**{symbol: 1})


@pytest.mark.parametrize("rates", [(8, 9, 10, 11, 12, 13, 14, 15), (14,)])
@pytest.mark.parametrize("code_dtype", [torch.uint8, torch.int32])
def test_wide_window_codes_keep_the_high_bits(served, rates, code_dtype):
    from tessera.decode import _replay_window_codes

    rng = torch.Generator().manual_seed(18)
    table = torch.randint(0, 1 << 16, (1 << 18,), generator=rng)
    for start in (None, torch.arange(1, len(rates) + 1)):
        unit = _window_unit(rng, rates, 18, 4, start, torch.int32)
        want = reference_window_codes(unit.body_bits, rates, 18, start, table.to(code_dtype))
        got = _replay_window_codes(unit, table, code_dtype)
        assert got.dtype == code_dtype and torch.equal(got, want)
    assert served == calls()


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64, torch.uint16, torch.uint32, torch.uint64])
def test_integer_window_symbols_must_fit_a_byte(served, dtype):
    from tessera.decode import _replay_window_codes
    from tessera.errors import GrammarError

    unit = _window_unit(torch.Generator().manual_seed(8), (8,), 8, 2, None)
    table = torch.arange(256)
    unit.body_bits = torch.tensor([[0], [255]], dtype=dtype)
    assert _replay_window_codes(unit, table, torch.int32).tolist() == [[0], [255]]
    unit.body_bits = torch.tensor([[0], [256]], dtype=dtype)
    with pytest.raises(GrammarError, match="out of uint8 range"):
        _replay_window_codes(unit, table, torch.int32)
    assert served == calls(twr_window_codes_i32=1)


@pytest.mark.parametrize("value,reason", [
    (-1, "out of uint8 range"),
    (1.0, "integer tensor"), (1j, "integer tensor"), (True, "integer tensor")])
def test_window_codes_validate_before_narrowing(served, value, reason):
    from tessera.decode import _replay_window_codes
    from tessera.errors import GrammarError

    unit = _window_unit(torch.Generator().manual_seed(8), (8,), 8, 1, None)
    unit.body_bits = torch.tensor([[value]])
    with pytest.raises(GrammarError, match=reason):
        _replay_window_codes(unit, torch.arange(256), torch.int32)
    assert served == calls()


def test_a_window_rate_outside_the_window_raises_the_reference_message(served):
    from tessera.decode import _replay_window_codes
    from tessera.errors import GrammarError

    unit = _window_unit(torch.Generator().manual_seed(5), (4, 0, 4), 8, 16, None)
    with pytest.raises(GrammarError, match="rate 0 does not fit a 8-bit window"):
        _replay_window_codes(unit, torch.arange(256), torch.uint8)
    assert served == calls()


def _families():
    """Every tessera_wire family the serving contract publishes, plus a TCQ body at span 2."""
    from tessera.manifest import BodyKind, ScalePlaneKind
    from tessera.serving.contract import cached_serving_contract

    planes = {"channel": ScalePlaneKind.CHANNEL, "lut16": ScalePlaneKind.LUT}
    for f in cached_serving_contract()["formats"]:
        if f["kind"] != "tessera_wire":
            continue
        wire = f["allowable_rungs"]["wire"]
        recipe = {} if wire["plane"] == "channel" else dict(
            body=BodyKind.WINDOW, scale_plane=planes[wire["plane"]], window_bits=wire["window_bits"])
        yield pytest.param(f["grid"], recipe, id=f["family"])
    yield pytest.param("E2M1x2", dict(body=BodyKind.TCQ, span=2, scale_plane=ScalePlaneKind.LUT), id="tcq-span2")


_Q256 = {"E2M1x2": 512, "E4M3": 1536, "BF16": 768}


@pytest.mark.parametrize("grid, recipe", list(_families()))
def test_encode_read_and_shard_are_identical_with_the_engines(served, grid, recipe):
    """Encode, parse, decode, slice and re-serialize a unit with the engines and without."""
    from tessera.alphabet import grid_for_name
    from tessera.export import encode_linear_planes
    from tessera.slicing import slice_unit
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, read_unit_artifact
    from tessera.decode import reconstruct_unit
    from tessera.trellis import ConvCode

    weight = (torch.randn(64, 512, generator=torch.Generator().manual_seed(7)) * 0.02).contiguous()

    def run():
        exported, _unit, forests = encode_linear_planes(
            weight, grid=grid_for_name(grid), q256=_Q256[grid], name="w", verify=False,
            scale_refit=0, **recipe)
        parsed = parse_unit_artifact(exported.blob, device="cpu")
        rows = parsed.manifest.geometry.rows
        shard = slice_unit(parsed, rows=(rows // 2, rows))
        _m, _r, shard_blob = build_unit_artifact(
            shard, "w.rank1", parsed.forests or forests, parsed.manifest.branch.root_q256,
            parsed.code or ConvCode(), superblock=parsed.manifest.geometry.superblock_columns, fixture_id=None)
        return (exported.blob, read_unit_artifact(exported.blob, "cpu"),
                reconstruct_unit(shard, parsed.forests, parsed.code), shard_blob,
                read_unit_artifact(shard_blob, "cpu"))

    with _reference():
        want = run()
    got = run()
    from tessera.container import parse
    from tessera.manifest import BodyKind

    manifest = parse(got[0]).manifest
    if recipe.get("body") is BodyKind.TCQ:
        assert manifest.body is BodyKind.TCQ and manifest.span == 2
    assert got[0] == want[0] and got[3] == want[3]
    for a, b in zip(got[1:], want[1:]):
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and torch.equal(a, b)
    assert torch.equal(got[2], got[4])
    window = served["twr_window_codes_u8"] + served["twr_window_codes_i32"]
    packed = served["twr_pack_body_u8"] + served["twr_pack_body_i64"]
    assert served["twr_unpack_body"] > 0 and packed > 0
    assert (window > 0) is (manifest.body is BodyKind.WINDOW)


# -- the bridge marshals only what the reference would read the same way ------


def test_a_rate_list_that_does_not_match_the_plane_declines(served):
    """The bridge marshals its own snapshot of the rates and checks it against the plane."""
    from tessera import native_wire

    body = torch.zeros(8, 3, dtype=torch.uint8)
    for rates in ([4, 4], [4, 4, 4, 4], (4, 4, 2**70), iter((4, 4, 4))):
        assert native_wire.pack_body(body, rates, 1) is None
    assert served == calls()


def _unaligned(values: torch.Tensor) -> torch.Tensor:
    """``values`` copied into CPU storage that starts one byte past an aligned address."""
    raw = bytearray(values.numel() * values.element_size() + 1)
    view = torch.frombuffer(raw, dtype=values.dtype, offset=1, count=values.numel()).view(values.shape)
    view.copy_(values)
    assert view.data_ptr() % values.element_size() != 0
    return view


def test_unaligned_cpu_tensors_are_served(served):
    """A valid CPU tensor at an unaligned address is copied, never refused as a bad argument."""
    from tessera.decode import _replay_window_codes
    from tessera.wire import pack_body

    rates, span, rows = (3, 4, 5) * 7, 1, 40
    body = _random_body(torch.Generator().manual_seed(3), rates, span, rows).long()
    with _reference():
        plane = pack_body(body, rates, span)
    assert pack_body(_unaligned(body), rates, span) == plane
    rng = torch.Generator().manual_seed(4)
    start = torch.randint(0, 1 << 8, (len(rates),), generator=rng)
    unit = _window_unit(rng, rates, 8, rows, _unaligned(start))
    table = _unaligned(torch.randint(0, 200, (256,), generator=rng, dtype=torch.int32))
    with _reference():
        want = _replay_window_codes(unit, table, torch.int32)
    assert torch.equal(_replay_window_codes(unit, table, torch.int32), want)
    assert served == calls(twr_pack_body_i64=1, twr_window_codes_i32=1)


@pytest.mark.parametrize("case", ["table_2d", "table_long", "start_2d", "start_scalar", "rate_huge"])
def test_invalid_window_shapes_and_rates_fail_closed(served, case):
    from tessera.errors import GrammarError
    from tessera.decode import _replay_window_codes

    rng = torch.Generator().manual_seed(21)
    rates, l_bits, rows = (4, 3, 4), 8, 12
    unit = _window_unit(rng, rates, l_bits, rows, None)
    table = torch.randint(0, 200, (256,), generator=rng)
    if case == "table_2d":
        table = table.reshape(256, 1)
    elif case == "table_long":
        table = torch.cat([table, table])
    elif case == "start_2d":
        unit.initial_state = torch.randint(0, 256, (3, 1), generator=rng)
    elif case == "start_scalar":
        unit.initial_state = torch.tensor([7])
    else:
        unit.rates = (4, 2**70, 4)
    with pytest.raises(GrammarError, match="rate|table|start"):
        _replay_window_codes(unit, table, torch.uint8)
    assert served == calls()


_FORK = """
import os, sys, warnings
import torch
from tessera import native_wire
from tessera.wire import pack_body, unpack_body

served = []
real = native_wire._call
native_wire._call = lambda lib, name, *args: served.append(real(lib, name, *args)) or served[-1]
rates, rows = (4,) * 300, 512
body = torch.randint(0, 16, (rows, 300), generator=torch.Generator().manual_seed(8), dtype=torch.uint8)
plane = pack_body(body, rates, 1)  # the parent's pool exists, with live workers, from here on
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)  # fork() of a multi-threaded process
    pid = os.fork()
if pid == 0:
    before = sum(served)
    ok = torch.equal(unpack_body(plane, rates, rows, "cpu", 1), body) and pack_body(body, rates, 1) == plane
    os._exit(0 if ok and sum(served) - before == 2 else 1)
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status) or (sum(served) != 1))
"""


def test_a_forked_child_runs_the_engines():
    """A child forked while the parent's pool has live workers builds its own pool instead of
    waiting on workers that do not exist in the child, and both are served by the engines."""
    env = dict(os.environ, RAYON_NUM_THREADS="2", PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-c", _FORK], env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=120)  # a bound on failure, not the expected time
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        pytest.fail("the forked child never finished: an engine waited on its parent's pool")
    assert code == 0


# -- both paths against the test-only bit-by-bit oracles -----------------------


@pytest.mark.parametrize("rates, span, rows", [c for c in _BODY_CASES if len(c[0]) <= 40])
def test_both_body_paths_match_the_bit_by_bit_oracle(rates, span, rows):
    import _wire_reference as oracle

    from tessera.wire import pack_body, unpack_body

    body = _random_body(torch.Generator().manual_seed(rows + 7 * span), rates, span, rows)
    want_plane = oracle.pack(body.tolist(), rates, span)
    assert oracle.unpack(want_plane, rates, rows, span) == body.tolist()
    for arm in (contextlib.nullcontext, _reference):
        with arm():
            assert pack_body(body, rates, span) == want_plane
            assert unpack_body(want_plane, rates, rows, "cpu", span).tolist() == body.tolist()


@pytest.mark.parametrize("with_start", [False, True])
def test_both_window_paths_match_the_bit_by_bit_oracle(with_start):
    import _wire_reference as oracle

    from tessera.decode import _replay_window_codes

    rng = torch.Generator().manual_seed(31)
    rates, l_bits, rows = (3, 4, 5, 8, 1), 8, 300
    start = torch.randint(0, 256, (len(rates),), generator=rng) if with_start else None
    unit = _window_unit(rng, rates, l_bits, rows, start)
    table = torch.randint(0, 200, (256,), generator=rng)
    want = oracle.window_codes(unit.body_bits.tolist(), rates, l_bits,
                               None if start is None else start.tolist(), table.tolist())
    for arm in (contextlib.nullcontext, _reference):
        with arm():
            assert _replay_window_codes(unit, table, torch.int32).tolist() == want


_FORK_UNDER_LOCK = """
import os, sys, threading, warnings
import torch
from tessera import native_wire
from tessera.wire import pack_body

real = native_wire._configured
entered, release = threading.Event(), threading.Event()


def slow():
    entered.set()
    release.wait()
    return real()


native_wire._configured = slow
caller = threading.Thread(target=native_wire.engine)
caller.start()
assert entered.wait(60) and native_wire._LOCK.locked()  # another thread is inside engine(), holding the lock
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)  # fork() of a multi-threaded process
    pid = os.fork()
if pid == 0:
    native_wire._configured = real
    body = torch.randint(0, 16, (64, 40), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    plane = pack_body(body, (4,) * 40, 1)
    os._exit(0 if isinstance(plane, bytes) and len(plane) == 64 * 40 // 2 else 1)
release.set()
caller.join()
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status))
"""


def test_a_child_forked_while_another_thread_holds_the_engine_lock_still_runs():
    """``engine()``'s lock is re-made in a forked child: the thread holding it in the
    parent does not exist there, so the child's first engine call must not wait on it."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-c", _FORK_UNDER_LOCK], env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=120)  # a bound on failure, not the expected time
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        pytest.fail("the forked child waited on an engine lock held by a thread that is not there")
    assert code == 0


def test_cpu_paths_never_recover_from_a_decline(monkeypatch):
    from tessera.decode import _replay_window_codes
    from tessera.errors import GrammarError
    from tessera.wire import pack_body, unpack_body

    unit = _window_unit(torch.Generator().manual_seed(14), (2,), 2, 1, None)
    for name in ("pack_body", "unpack_body", "window_codes"):
        monkeypatch.setattr(native_wire, name, lambda *args: None)
    for call in (lambda: pack_body(unit.body_bits, unit.rates),
                 lambda: unpack_body(b"\x00", unit.rates, 1),
                 lambda: _replay_window_codes(unit, torch.arange(4), torch.uint8)):
        with pytest.raises((GrammarError, native_wire.WireEngineError), match="declined"):
            call()


def test_cpu_width_limits_and_normalization(served):
    from tessera.decode import _replay_window_codes
    from tessera.errors import GrammarError
    from tessera.wire import pack_body

    unit = _window_unit(torch.Generator().manual_seed(12), (2,), 2, 2, None)
    unit.body_bits = torch.tensor([[1], [2]], dtype=torch.int16)
    assert pack_body(unit.body_bits, unit.rates) == b"\x60"
    assert _replay_window_codes(unit, torch.arange(4), torch.uint8).tolist() == [[1], [2]]
    assert served == calls(twr_pack_body_i64=1, twr_window_codes_u8=1)
    with pytest.raises(GrammarError, match="32"):
        pack_body(unit.body_bits, (33,))
    unit.window_bits = native_wire._MAX_WINDOW_BITS + 1
    with pytest.raises(GrammarError, match="window"):
        _replay_window_codes(unit, torch.arange(4), torch.uint8)
