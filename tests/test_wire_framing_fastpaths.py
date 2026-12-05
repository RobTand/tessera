"""Tests for per-distinct-rate wire framing, schedule validation, and unpack fast paths."""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

import tessera.grammar as grammar
import tessera.layout as layout
import tessera.wire as wire
from tessera.errors import GrammarError
from tessera.manifest import Geometry
from tessera.planes import PlaneLayout


class _CustomInt(int):
    """Subclass of int that must bypass exact-int fast paths."""


def test_grammar_distinct_rate_fast_paths_bound_per_column_calls(monkeypatch):
    """Rate validation, completion sizing, and terminal checks must scale with
    distinct rates rather than calling `_check_rate` per column."""
    uniform = grammar.bresenham_rate_schedule(Fraction(7, 1), 2048, cap=7)
    mixed = grammar.bresenham_rate_schedule(Fraction(13, 2), 2048, cap=7)
    # Repeat call returns the cached schedule object.
    assert grammar.bresenham_rate_schedule(Fraction(13, 2), 2048, cap=7) is mixed
    assert uniform == (7,) * 2048
    assert sum(mixed) == 13 * 1024 and set(mixed) == {6, 7}

    calls = 0
    orig_check = grammar._check_rate

    def spy_check(rate, cap=grammar.C_FULL_BITS):
        nonlocal calls
        calls += 1
        return orig_check(rate, cap)

    monkeypatch.setattr(grammar, "_check_rate", spy_check)

    for rates, root, cap in (
        (uniform, Fraction(7, 1), 7),
        (mixed, Fraction(13, 2), 7),
    ):
        distinct = len(set(rates))
        calls = 0
        grammar.validate_rate_schedule(rates, root, cap)
        assert calls <= distinct, f"validate_rate_schedule called _check_rate {calls} times"

        calls = 0
        widths_full = grammar.completion_widths(rates, cap=cap)
        assert calls <= distinct, f"completion_widths(full) called _check_rate {calls} times"
        assert widths_full == tuple(cap - r for r in rates)

        calls = 0
        widths_zero = grammar.completion_widths(rates, cap=cap, limit=0)
        assert calls <= distinct, f"completion_widths(0) called _check_rate {calls} times"
        assert widths_zero == (0,) * len(rates)

        calls = 0
        steps = 256
        full_elems = sum(widths_full) * steps
        assert grammar.completion_limit_from_elements(full_elems, rates, steps, cap=cap) is None
        assert calls <= distinct, f"completion_limit_from_elements called _check_rate {calls} times"
        assert grammar.completion_level_counts(widths_full, steps) == tuple(
            steps * sum(1 for w in widths_full if w >= lv)
            for lv in range(1, max(widths_full, default=0) + 1)
        )

        # Layout build_terminal_extent must also scale with distinct rates.
        geom = Geometry(
            rows=512, columns=2048, superblock_columns=256,
            group_weights=32, half_weights=16, quantizable_params=512 * 2048,
        )
        spec = layout.TerminalSpec("full", widths_full, with_scale_base=False, with_diagonals=False)
        planes = layout.build_plane_extents(
            geom, rates, 512, 512, cap=cap, arity=2, spec=spec,
            with_diagonals=False, layout=PlaneLayout.LADDER,
        )
        calls = 0
        ext = layout.build_terminal_extent(
            geom, rates, spec, planes, 512, 512, cap=cap, arity=2,
        )
        assert calls <= distinct, f"build_terminal_extent called _check_rate {calls} times"
        assert ext.exact_bytes > 0

    # Restore `_check_rate` and verify exact refusal order, edge types, and
    # live `LEGAL_RATES` validation on the same fast paths.
    monkeypatch.undo()
    # Multi-error refusal order: first invalid element wins.
    with pytest.raises(GrammarError, match="rate 9 outside"):
        grammar.validate_rate_schedule((9, 0), Fraction(9, 2), cap=3)
    with pytest.raises(GrammarError, match="rate 0 is below"):
        grammar.validate_rate_schedule((0, 9), Fraction(9, 2), cap=3)
    with pytest.raises(GrammarError, match="rate 9 outside"):
        grammar.completion_widths((9, 0), cap=3, limit=-1)
    with pytest.raises(GrammarError, match="completion limit -1 is negative"):
        grammar.completion_widths((1, 2), cap=3, limit=-1)
    with pytest.raises(GrammarError, match="completion limit -1 is negative"):
        grammar.completion_widths((), cap=3, limit=-1)
    assert grammar.completion_widths((), cap=3) == ()
    assert grammar.completion_level_counts((), 16) == ()
    with pytest.raises(GrammarError, match="negative completion width"):
        grammar.completion_level_counts((0, -1, 2), 16)

    # Integral float and custom int subclass keep original per-element behavior.
    assert grammar.completion_widths((1.0, 1), cap=3) == (2.0, 2)
    assert type(grammar.completion_widths((1.0, 1), cap=3)[0]) is float
    assert grammar.completion_widths((_CustomInt(2), 1), cap=3) == (1, 2)
    with pytest.raises(GrammarError, match="rate 1.5 outside"):
        grammar.validate_rate_schedule((1.5, 1.5), Fraction(3, 2), cap=3)

    # build_terminal_extent reports the exact first offending column.
    geom = Geometry(
        rows=16, columns=4, superblock_columns=4,
        group_weights=4, half_weights=4, quantizable_params=64,
    )
    rates = (2, 3, 2, 3)
    bad_spec = layout.TerminalSpec("bad", (1, 2, 5, 0), with_scale_base=False, with_diagonals=False)
    planes = layout.build_plane_extents(
        geom, rates, 16, 16, cap=3, arity=1, with_diagonals=False,
    )
    with pytest.raises(GrammarError, match="column 1: completion 2 exceeds capacity 0"):
        layout.build_terminal_extent(geom, rates, bad_spec, planes, 16, 16, cap=3, arity=1)

    # Live LEGAL_RATES check still runs even when Bresenham sequence cache is warm.
    assert grammar.bresenham_rate_schedule(Fraction(3, 1), 8, cap=3) == (3,) * 8
    monkeypatch.setattr(grammar, "LEGAL_RATES", (1, 2))
    monkeypatch.setattr(grammar, "_LEGAL_RANGE", range(1, 3))
    with pytest.raises(GrammarError, match="rate 3 outside"):
        grammar.bresenham_rate_schedule(Fraction(3, 1), 8, cap=3)


def test_unpack_body_bounds_field_widths_calls_and_preserves_parity(monkeypatch):
    """`wire.unpack_body` calls `field_widths` per distinct rate, not per column,
    and round-trips bit-identically on uniform and mixed schedules."""
    rows = 16
    fw_calls = 0
    orig_fw = wire.field_widths

    def spy_fw(rate, sp):
        nonlocal fw_calls
        fw_calls += 1
        return orig_fw(rate, sp)

    monkeypatch.setattr(wire, "field_widths", spy_fw)
    for rates, span in (((3,) * 64, 2), (grammar.bresenham_rate_schedule(Fraction(5, 2), 64, cap=3), 2)):
        g = torch.Generator(device="cpu").manual_seed(99)
        body = torch.zeros((rows, len(rates)), dtype=torch.uint8)
        for col, r in enumerate(rates):
            for step in range(rows):
                w = r if (step % span == 0) else (r + 1)
                body[step, col] = int(torch.randint(0, 1 << w, (1,), generator=g).item())
        blob = wire.pack_body(body, rates, span)

        fw_calls = 0
        unpacked = wire.unpack_body(blob, rates, rows, device="cpu", span=span)
        assert torch.equal(unpacked, body)
        # CPU path calls field_widths once per distinct rate in the header check,
        # plus once per column inside _column_from_bits when unpacking on CPU;
        # verify the header check itself didn't add O(cols) calls by checking
        # total <= len(set(rates)) + len(rates).
        assert fw_calls <= len(set(rates)) + len(rates)

    # With `_column_from_bits` stubbed out, only `unpack_body`'s framing
    # validation calls `field_widths` (once per distinct rate, not per column).
    rates_wide = (7,) * 2048
    blob_wide = wire.pack_body(torch.zeros((8, 2048), dtype=torch.uint8), rates_wide, 2)
    monkeypatch.setattr(wire, "_column_from_bits", lambda bits, r, s, n: torch.zeros(n, dtype=torch.uint8).numpy())
    fw_calls = 0
    wire.unpack_body(blob_wide, rates_wide, 8, device="cpu", span=2)
    assert fw_calls == 1, f"expected 1 field_widths call for uniform 2048-col schedule, got {fw_calls}"


def test_unpack_body_fallback_preserves_width_device_and_sign_order():
    """Fallback non-exact-int schedules evaluate field widths before
    `torch.device(...)` and keep sign checks behind CUDA dispatch conditions."""

    class RaisingAddRate(int):
        def __add__(self, other):
            raise RuntimeError("unexpected __add__ in field_widths")

    with pytest.raises(RuntimeError, match="unexpected __add__ in field_widths"):
        wire.unpack_body(b"\x80", (RaisingAddRate(1),), 1, device="not_a_device")

    class RaisingSecondSubSpan(int):
        def __new__(cls, value):
            obj = super().__new__(cls, value)
            obj._sub_calls = 0
            return obj

        def __sub__(self, other):
            self._sub_calls += 1
            if self._sub_calls >= 2:
                raise RuntimeError("second span __sub__ in field_widths")
            return super().__sub__(other)

    with pytest.raises(RuntimeError, match="second span __sub__ in field_widths"):
        wire.unpack_body(
            b"\xc0", (1, 1), 1, device="not_a_device", span=RaisingSecondSubSpan(1)
        )

    class RaisingGtRate(int):
        def __gt__(self, other):
            raise RuntimeError("unexpected __gt__ comparison")

    unpacked = wire.unpack_body(b"\x80", (RaisingGtRate(1),), 1, device="cpu")
    assert unpacked.shape == (1, 1)
    assert int(unpacked[0, 0].item()) == 1

    if torch.cuda.is_available():
        wide = wire.unpack_body(b"\x80\x00", (RaisingGtRate(9),), 1, device="cuda")
        assert wide.device.type == "cuda"
        assert wide.dtype == torch.int32
        assert int(wide[0, 0].item()) == 256
