"""Shared fixtures for routed fused e2m1 tests."""
from __future__ import annotations
import torch
L = 14
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)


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
    """The CUDA intake's unit (``routed_fused_e2m1.e2m1_tail``): its last tile cut to whole items."""
    from tessera.compact_prep import prepare_window_lut_compact
    from tessera.routed_fused_e2m1 import TAIL_TUPLES
    from tessera.unit_artifact import parse_compact_wire

    return prepare_window_lut_compact(parse_compact_wire(blob, device="cuda", name="w"), device="cuda",
                                      **{"tail": TAIL_TUPLES, **cut})


def _a_deq(x, gs):
    """The activation the kernel multiplies: ``scaled_fp4_quant(x, gs)`` dequantised."""
    from tessera.kernel_a4 import a4_quantize_activation

    codes, sfa = a4_quantize_activation(x, torch.tensor(gs, dtype=torch.float32, device="cuda"))
    c = codes.to(torch.int64)
    nib = torch.stack([c & 15, c >> 4], dim=2).reshape(c.shape[0], -1)
    return E2M1.cuda()[nib] * sfa.view(torch.float8_e4m3fn).double().repeat_interleave(16, dim=1)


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
