"""Plan and check the RDNA dense short_conv and LM-head projections at decode batch sizes (#2482)."""
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROWS = (2048, 6144, 128000)  # short_conv roles and out_proj, the fused in_proj, the LFM2.5 LM head
BATCHES = (1, 4, 8, 16, 32)
K, WINDOW = 2048, 14
SPEC = importlib.util.spec_from_file_location("bench_rdna4_shortconv_lmhead",
                                              ROOT / "experiments/bench_rdna4_shortconv_lmhead.py")
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def test_launch_plan_runs_every_tile_once_with_batch_invariant_parts(tmp_path):
    binary = tmp_path / "plan"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-I", ROOT / "src/tessera/serving/csrc",
                    ROOT / "tests/csrc/rdna4_shortconv_lmhead_plan.hip", "-o", binary], check=True)
    result = subprocess.run([binary], capture_output=True, text=True)
    print(result.stdout, end="")
    assert result.returncode == 0, result.stderr
    rows = [dict(field.split("=", 1) for field in line.split()) for line in result.stdout.splitlines()]
    assert {(r["family"], int(r["m"])) for r in rows} == {(f, m) for f in ("bf16", "a4") for m in BATCHES}


def live():
    torch = pytest.importorskip("torch")
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token
    arch = probed_platform_token(0, torch) if torch.version.hip and torch.cuda.is_available() else None
    if arch not in SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    return torch, arch


def replay(torch, codes, rate, table):
    """Table entries of each window state down every column from a zero start."""
    from tessera.decode import replay_window
    return torch.cat([table[replay_window(chunk, WINDOW, rate)] for chunk in codes.split(256, 1)], 1)


def matmul(torch, a, w, value=lambda part: part.float()):
    return torch.cat([a @ value(part).T for part in w.split(16384)], 1)


def a4_wire(torch, g, pairs, rate, table, device="cuda"):
    """One W4A4 role whose scale table reads 1.0 for every nibble."""
    from tessera.compact_prep import WindowLutUnit
    from tessera.rdna_regdirect_a4 import repack_a4_unit

    n = 2 * pairs.shape[0]
    return repack_a4_unit(WindowLutUnit(
        BENCH.uniform_rep(torch, pairs, rate), table,
        torch.randint(256, (n // 2 * (K // 16),), generator=g, dtype=torch.uint8),
        torch.full((16,), 0x38, dtype=torch.uint8), 1., WINDOW, n, K, 2, 16, torch.zeros(K, dtype=torch.int32), 0)).to(device)


def bf16_role(torch, g, rows, rate, device="cuda"):
    from tessera.rdna_fragment_wire import repack_codes
    from tessera.rdna_regdirect_bf16 import BF16Stack

    wire = repack_codes(torch.randint(1 << rate, (rows, K), generator=g, dtype=torch.uint8), (rate,) * K,
                        projection_group="down", window_bits=WINDOW)
    return BF16Stack(wire.to(device), torch.randn(1, 1, 1 << WINDOW, generator=g).bfloat16().to(device),
                     torch.rand(1, 1, rows, generator=g).to(device))


def a4_role(torch, g, rows, rate, device="cuda"):
    wire = a4_wire(torch, g, torch.randint(1 << rate, (rows // 2, K), generator=g, dtype=torch.uint8), rate,
                   torch.randint(256, (1 << WINDOW,), generator=g, dtype=torch.uint8), device)
    return replace(wire, scale_lut=torch.randint(0x30, 0x40, (1, 1, 16), generator=g, dtype=torch.uint8).to(device))


def e2m1(nib):
    import torch
    mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[(nib & 7).long()]
    return torch.where(nib < 8, mag, -mag)


@pytest.mark.parametrize("rate", range(1, 9))
def test_a4_fixture_packs_every_rate(rate):
    """The live W4A4 checks run at every rate, so their fixture packs every rate that the kernel reads."""
    torch = pytest.importorskip("torch")
    from tessera.kernel_window_gemv import unpack_tile_words
    from tessera.rdna_regdirect_a4 import decode_a4_fragment

    g = torch.Generator().manual_seed(rate)
    pairs = torch.randint(1 << rate, (539, K), generator=g, dtype=torch.uint8)  # the last tile is partial
    table = torch.randint(256, (1 << WINDOW,), generator=g, dtype=torch.uint8)
    assert torch.equal(unpack_tile_words(BENCH.uniform_rep(torch, pairs, rate), dtype=torch.uint8), pairs)
    nibbles = replay(torch, pairs, rate, table)
    expected = torch.stack((nibbles >> 4, nibbles & 15), 1).reshape(2 * len(pairs), K)
    assert torch.equal(decode_a4_fragment(a4_wire(torch, g, pairs, rate, table, "cpu"))[0, 0], expected)


# Quarter-unit weights and small integer inputs keep every FP32 partial sum exact, so every reduction
# order gives the same bits. gfx1151 WMMA cancels signed products in one's complement: it reads same-sign data.
@pytest.mark.parametrize("rate", range(1, 9))
def test_bf16_dense_is_exact_and_batch_invariant(rate):
    torch, arch = live()
    from tessera.rdna_fragment_wire import repack_codes
    from tessera.rdna_regdirect_bf16 import BF16Stack, dense, dump

    g = torch.Generator().manual_seed(2482 + rate)
    signed = arch == "gfx1201"
    codes = torch.randint(1 << rate, (max(ROWS), K), generator=g, dtype=torch.uint8)
    levels = torch.randint(1, 9, (1 << WINDOW,), generator=g) * .25
    table = (levels * (torch.randint(0, 2, levels.shape, generator=g) * 2 - 1) if signed else levels).bfloat16()
    x = torch.randint(-3 if signed else 1, 4, (max(BATCHES), K), generator=g).bfloat16()
    scales = 2. ** (torch.arange(max(ROWS)) % 3 - 1)
    weights = replay(torch, codes, rate, table)
    expected = (matmul(torch, x.float(), weights) * scales).bfloat16()
    noise = torch.randn(1 << WINDOW, generator=g).bfloat16().view(1, 1, -1).cuda()
    xr = torch.randn(max(BATCHES), K, generator=g).bfloat16().cuda()
    whole = repack_codes(codes, (rate,) * K, projection_group="down", window_bits=WINDOW)
    for n in ROWS:
        wire = whole.tile_rows(range(n // 64)).to("cuda")
        stack = BF16Stack(wire, table.view(1, 1, -1).cuda(), scales[:n].view(1, 1, n).cuda())
        assert torch.equal(dump(stack)[0, 0].cpu(), weights[:n])
        for m in BATCHES:
            assert torch.equal(dense(x[:m].cuda(), stack).cpu(), expected[:m, :n]), (n, m)
        # Signed noise rounds in every FP32 add. Each row keeps its bits at every batch size.
        rough = BF16Stack(wire, noise, torch.rand(1, 1, n, generator=g).cuda())
        full = dense(xr, rough)
        for m in BATCHES:
            assert torch.equal(dense(xr[:m], rough), full[:m]), (n, m)


@pytest.mark.parametrize("rate", range(1, 9))
def test_a4_dense_is_exact_and_batch_invariant(rate):
    torch, arch = live()
    from tessera import rdna_regdirect_a4 as rd

    g = torch.Generator().manual_seed(2482 + rate)
    mask = 0xff if arch == "gfx1201" else 0x77
    pairs = torch.randint(1 << rate, (max(ROWS) // 2, K), generator=g, dtype=torch.uint8)
    table = torch.randint(256, (1 << WINDOW,), generator=g, dtype=torch.uint8) & mask
    a = torch.randint(256, (max(BATCHES), K // 2), generator=g, dtype=torch.uint8) & mask
    unit_scales = torch.full((max(BATCHES), K // 16), 0x38, dtype=torch.uint8).cuda()
    nibbles = replay(torch, pairs, rate, table)
    nibbles = torch.stack((nibbles >> 4, nibbles & 15), 1).reshape(max(ROWS), K)
    expected = matmul(torch, e2m1(torch.stack((a & 15, a >> 4), -1).flatten(1)), nibbles, e2m1).bfloat16()
    ar = torch.randint(256, (max(BATCHES), K // 2), generator=g, dtype=torch.uint8).cuda()
    ar_scales = torch.randint(0x30, 0x40, (max(BATCHES), K // 16), generator=g, dtype=torch.uint8).cuda()
    for n in ROWS:
        wire = a4_wire(torch, g, pairs[:n // 2], rate, table)
        assert torch.equal(rd.dump(wire)[0, 0].cpu(), nibbles[:n])
        for m in BATCHES:
            assert torch.equal(rd.dense(wire, a[:m].cuda(), unit_scales[:m]).cpu(), expected[:m, :n]), (n, m)
        # Mixed weight and activation scales round in every FP32 add. Each row keeps its bits at every batch size.
        rough = replace(wire, scale_lut=torch.randint(0x30, 0x40, (1, 1, 16), generator=g, dtype=torch.uint8).cuda())
        full = rd.dense(rough, ar, ar_scales, input_global=.75)
        for m in BATCHES:
            assert torch.equal(rd.dense(rough, ar[:m], ar_scales[:m], input_global=.75), full[:m]), (n, m)


def test_dense_refuses_an_output_over_its_activations_or_weights():
    torch = pytest.importorskip("torch")
    from tessera import rdna_regdirect_a4 as a4
    from tessera.errors import GrammarError
    from tessera.rdna_regdirect_bf16 import dense

    g, rows = torch.Generator().manual_seed(2482), 64
    stack, wire = bf16_role(torch, g, rows, 4, "cpu"), a4_role(torch, g, rows, 4, "cpu")
    x = torch.zeros(4, K).bfloat16()
    codes, scales = torch.zeros(4, K // 2, dtype=torch.uint8), torch.full((4, K // 16), 0x38, dtype=torch.uint8)
    for out in (x[:, :rows], stack.wire.words.view(torch.bfloat16)[:4 * rows].view(4, rows)):
        with pytest.raises(GrammarError, match="overlaps"):
            dense(x, stack, out=out)
    for out in (codes.view(torch.bfloat16)[:, :rows], wire.words.view(torch.bfloat16)[:4 * rows].view(4, rows)):
        with pytest.raises(GrammarError, match="overlaps"):
            a4.dense(wire, codes, scales, out=out)
    # A lazy negative FP8 view of the output's own bytes. The check reads that view, not a resolved copy of it.
    out = torch.arange(4 * rows).bfloat16().view(4, rows)
    before = out.clone()
    with pytest.raises(GrammarError, match="overlaps"):
        a4.dense(wire, codes, out.view(torch.float8_e4m3fn)._neg_view(), out=out)
    assert torch.equal(out, before)


def test_native_run_refuses_an_output_over_what_it_reads():
    """run() refuses before it clones a plane or launches. A row gap of the output that holds the input is no hit."""
    torch, _ = live()
    from math import inf
    from tessera import rdna_regdirect_a4 as a4
    from tessera import rdna_regdirect_bf16 as bf16

    g, rows = torch.Generator().manual_seed(2482), 64
    stack, wire = bf16_role(torch, g, rows, 4), a4_role(torch, g, rows, 4)
    codes = torch.randint(256, (4, K // 2), generator=g, dtype=torch.uint8).cuda()
    scales = torch.full((4, K // 16), 0x38, dtype=torch.uint8).cuda()
    buf = torch.randn(4 * (rows + 4 * K), generator=g).bfloat16().cuda()
    x, gapped = buf[rows:rows + 4 * K].view(4, K), buf.view(4, -1)[:, :rows]

    def bf16_run(out):
        bf16._extension(x).run((*stack.wire.planes(), stack.tables), (x, stack.scales), [], out, rows, WINDOW, 1, 0,
                               inf, 16)

    def a4_run(out):
        a4._extension(codes).run(wire.planes(), (codes, scales), [], out, rows, WINDOW, 1, inf, 1., 0, None, 1.,
                                 False, None)

    bf16_run(gapped)
    assert torch.equal(gapped, bf16.dense(x.clone(), stack))
    for run, read in ((bf16_run, x), (bf16_run, stack.wire.words), (bf16_run, stack.tables), (a4_run, codes),
                      (a4_run, scales), (a4_run, wire.words), (a4_run, wire.scale_plane)):
        before, flat = read.clone(), read.view(torch.bfloat16).flatten()
        with pytest.raises(RuntimeError, match="overlaps an input or weight plane"):
            run(flat[:min(flat.numel(), 8 * rows)].view(4, -1)[:, :rows])
        assert torch.equal(read, before)


def test_roles_write_their_own_columns_of_one_output():
    """short_conv.in_proj serves three 2048-row roles. Each writes its columns; the result equals the roles side by side."""
    torch, _ = live()
    from tessera import rdna_quant
    from tessera import rdna_regdirect_a4 as a4
    from tessera.rdna_regdirect_bf16 import dense
    from tessera.serving.rdna_a4_dispatch import _rdna_dense_e2m1
    from tessera.serving.rdna_window_dispatch import _rdna_dense_bf16

    g, rows, rate = torch.Generator().manual_seed(2482), 2048, 5
    x = torch.randn(max(BATCHES), K, generator=g).bfloat16().cuda()
    bf16 = [bf16_role(torch, g, rows, rate) for _ in range(3)]
    e2m1_roles = [a4_role(torch, g, rows, rate) for _ in range(3)]
    bf16_planes = [list(planes) for planes in zip(*((*s.wire.planes(), s.tables, s.scales) for s in bf16))]
    a4_planes = [list(planes) for planes in zip(*(w.planes() for w in e2m1_roles))]
    for m in BATCHES:
        got = _rdna_dense_bf16(x[:m], *bf16_planes, [rows] * 3, [WINDOW] * 3)
        assert torch.equal(got, torch.cat([dense(x[:m], s) for s in bf16], 1)), m
        codes, scales = rdna_quant.e2m1_group16_ue4m3_static(x[:m], .75)
        got = _rdna_dense_e2m1(x[:m], *a4_planes, [rows] * 3, [WINDOW] * 3, .75)
        assert torch.equal(got, torch.cat([a4.dense(w, codes, scales, input_global=.75) for w in e2m1_roles], 1)), m
    # 2048 rows store through the Split-K reducer at M = 1. 16384 rows hold one canonical part, so the
    # producer stores every row itself. Either way a role writes only its third of the wider output.
    # An odd row stride breaks the 8-byte row alignment, so the reducer stores one value at a time.
    codes, scales = rdna_quant.e2m1_group16_ue4m3_static(x, .75)
    for n in (rows, 16384):
        b, w = bf16_role(torch, g, n, rate), a4_role(torch, g, n, rate)
        for m, pad in ((1, 0), (1, 1), (max(BATCHES), 0), (max(BATCHES), 1)):
            for project, alone in ((lambda out: dense(x[:m], b, out=out), dense(x[:m], b)),
                                   (lambda out: a4.dense(w, codes[:m], scales[:m], input_global=.75, out=out),
                                    a4.dense(w, codes[:m], scales[:m], input_global=.75))):
                wide = torch.full((m, 3 * n + pad), float("nan"), dtype=torch.bfloat16, device="cuda")
                project(wide[:, n:2 * n])
                assert torch.equal(wide[:, n:2 * n], alone), (n, m, pad)
                assert wide[:, :n].isnan().all() and wide[:, 2 * n:].isnan().all(), (n, m, pad)


def test_one_role_returns_its_own_output_and_roles_share_one(monkeypatch):
    """out_proj and an LM head call dense with no output view. Only several roles slice one output."""
    torch = pytest.importorskip("torch")
    from tessera import rdna_quant, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.serving.rdna_a4_dispatch import _rdna_dense_e2m1
    from tessera.serving.rdna_window_dispatch import _rdna_dense_bf16

    g, rows, x, seen = torch.Generator().manual_seed(2482), 64, torch.zeros(2, K).bfloat16(), []

    def dense(*args, out=None, **kwargs):
        seen.append(out)
        return torch.ones(2, rows).bfloat16() if out is None else out.fill_(1)

    monkeypatch.setattr(rdna_regdirect_bf16, "dense", dense)
    monkeypatch.setattr(rdna_regdirect_a4, "dense", dense)
    monkeypatch.setattr(rdna_quant, "e2m1_group16_ue4m3_static", lambda x, input_global: (None, None))
    bf16 = [bf16_role(torch, g, rows, 4, "cpu") for _ in range(3)]
    e2m1_roles = [a4_role(torch, g, rows, 4, "cpu") for _ in range(3)]
    for n in (1, 3):
        seen.clear()
        bf16_planes = [list(planes) for planes in zip(*((*s.wire.planes(), s.tables, s.scales) for s in bf16[:n]))]
        a4_planes = [list(planes) for planes in zip(*(w.planes() for w in e2m1_roles[:n]))]
        for got in (_rdna_dense_bf16(x, *bf16_planes, [rows] * n, [WINDOW] * n),
                    _rdna_dense_e2m1(x, *a4_planes, [rows] * n, [WINDOW] * n, 1.)):
            assert got.shape == (2, n * rows) and got.eq(1).all(), n
        assert [None if out is None else out.stride(0) for out in seen] == [None if n == 1 else n * rows] * 2 * n
