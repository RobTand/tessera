"""Plan and check the RDNA dense short_conv and LM-head projections at decode batch sizes (#2482)."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROWS = (2048, 6144, 128000)  # short_conv roles and out_proj, the fused in_proj, the LFM2.5 LM head
BATCHES = (1, 4, 8, 16, 32)
K, WINDOW = 2048, 14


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


def e2m1(nib):
    import torch
    mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[(nib & 7).long()]
    return torch.where(nib < 8, mag, -mag)


# Quarter-unit weights and small integer inputs keep every FP32 partial sum exact, so every reduction
# order gives the same bits. gfx1151 WMMA cancels signed products in one's complement: it reads same-sign data.
@pytest.mark.parametrize("rate", range(2, 9))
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


@pytest.mark.parametrize("rate", range(2, 9))
def test_a4_dense_is_exact_and_batch_invariant(rate):
    torch, arch = live()
    from tessera.compact_prep import WindowLutUnit
    from tessera.kernel_window_gemv import repack_window_body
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
        unit = WindowLutUnit(repack_window_body(pairs[:n // 2], (rate,) * K), table,
                             torch.randint(256, (n // 2 * (K // 16),), generator=g, dtype=torch.uint8),
                             torch.full((16,), 0x38, dtype=torch.uint8), 1., WINDOW, n, K, 2, 16,
                             torch.zeros(K, dtype=torch.int32), 0)
        wire = rd.repack_a4_unit(unit).to("cuda")
        assert torch.equal(rd.dump(wire)[0, 0].cpu(), nibbles[:n])
        for m in BATCHES:
            assert torch.equal(rd.dense(wire, a[:m].cuda(), unit_scales[:m]).cpu(), expected[:m, :n]), (n, m)
        # Mixed weight and activation scales round in every FP32 add. Each row keeps its bits at every batch size.
        rough = replace(wire, scale_lut=torch.randint(0x30, 0x40, (1, 1, 16), generator=g, dtype=torch.uint8).cuda())
        full = rd.dense(rough, ar, ar_scales, input_global=.75)
        for m in BATCHES:
            assert torch.equal(rd.dense(rough, ar[:m], ar_scales[:m], input_global=.75), full[:m]), (n, m)
