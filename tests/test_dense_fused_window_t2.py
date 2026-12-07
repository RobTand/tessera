"""Check both dense FP8 libraries against the row quantizer and the decoded wire."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

import fused_bound as fb
from dense_fused_window_support import _role
from tessera import routed_fused as rf, two_term_fp8_cuda
from tessera.grammar import bresenham_rate_schedule
from tessera.metadata import FP8_T2
from tessera.serving.activation_attestation import published_placements, row_term_probes
from tessera.two_term_fp8 import quantize_e4m3_two_term

def require_cuda():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("dense WINDOW FP8 requires NVIDIA CUDA")


@pytest.fixture(params=("e4m3", "e4m3mma"))
def library(request, monkeypatch):
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "f16" if request.param == "e4m3" else "e4m3")
    return request.param


def test_packed_boundary_rows(library):
    quantize = rf.quantize_e4m3_two_term_packed
    with pytest.raises((ValueError, RuntimeError), match="CUDA"):
        quantize(torch.zeros(1, 64), library=library)
    require_cuda()
    for k in (64, 2048, 4096):
        rows = row_term_probes(FP8_T2, k)
        order = tuple(rows)
        for labels in (*published_placements(rows).values(), order[::-1], order[:1], order[1:],
                       order[:4], order[4:]):
            bits = torch.tensor([rows.get(label, (0,) * k) for label in labels], dtype=torch.int32)
            x = bits.short().view(torch.bfloat16).cuda()
            for v in (x, torch._neg_view(x)):
                hi, sh, lo, sl = quantize_e4m3_two_term(v)
                for pad in (False, True):
                    q, scale = quantize(v, library=library, pad_zero_row=pad)
                    raw = two_term_fp8_cuda.quantize_e4m3_two_term_packed(v, pad_zero_row=pad)
                    assert torch.equal(q.view(torch.uint8), raw[0].view(torch.uint8))
                    assert torch.equal(scale.view(torch.int32), raw[1].view(torch.int32))
                    assert torch.equal(q[:, :len(v)].view(torch.uint8), torch.stack((hi, lo)).view(torch.uint8))
                    assert torch.equal(scale.view(torch.int32), torch.stack((sh, sl)).view(torch.int32))
                    if pad:
                        assert q[:, -1].view(torch.uint8).count_nonzero() == 0
    q, s = quantize(x[:0], library=library)
    assert q.shape == (2, 0, k) and s.shape == (2, 0)


@pytest.mark.parametrize("q256", (896, 1024, 1152))
def test_dense_term_pairing_and_split_order(monkeypatch, library, q256):
    # Two logical tiles already occupy both SMs. A split adds only workspace traffic.
    assert rf.dense_k_split(33, 128, 256, 2, fixup=True, two_term=True) == 1
    require_cuda()
    k = 320                      # ten K chunks: S = 3 splits them 3/3/4, inside both launches' bounds
    gen = torch.Generator().manual_seed(274)
    rates = bresenham_rate_schedule(Fraction(q256, 256), k, cap=8)
    pairs = [_role("e4m3", rows=n, cols=k, init=torch.randint(16384, (k,), generator=gen),
                   seed=n, rates=rates, quantizer=None) for n in (132, 260)]
    roles = [rf.prepare_dense_role(b, two_term=True) for _, b in pairs]
    assert all(r.library == library for r in roles)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    for m in (0, 1, 2, 7, 16, 32, 33, 64, 65, 128, 192):
        x = torch.randn(m, k, generator=gen).bfloat16().cuda()
        q, scales = rf.quantize_e4m3_two_term_packed(x, library=library)
        out = x.new_empty((m, sum(r.rows for r in roles)))
        for split, wide in ((1, "0"), (1, "1"), (2, "0"), (3, "0")):
            monkeypatch.setenv(rf.ENV_WIDE, wide)
            monkeypatch.setattr(rf, "dense_k_split", lambda *args, **kw: split)
            executed = torch.zeros(2, dtype=torch.int64, device=x.device)
            rf.dense_forward_roles_t2(roles, q, scales, out, executed=executed)
            assert executed.tolist() == [m, m]
            for role, (expert, _), result in zip(roles, pairs, out.split([r.rows for r in roles], 1)):
                external = torch.empty_like(result, memory_format=torch.contiguous_format)
                for call in (lambda: rf.dense_forward_t2(role, q, scales, external, counter, executed=executed),
                             lambda: rf.dense_forward_roles_t2([role], q, scales, external, fixup=False,
                                                               executed=executed)):
                    executed.zero_()
                    call()
                    assert executed.tolist() == [m, m]
                    assert torch.equal(result.view(torch.int16), external.view(torch.int16))
                if m == 0:
                    continue
                w = fb.decoded_weight(expert, "e4m3").double().T
                dots = q.double() @ w
                sh, sl = scales.unsqueeze(-1)
                high = dots[0].float() * sh
                summed = torch.where((sl != 0) & (dots[1] != 0), torch.addcmul(high, dots[1].float(), sl), high)
                expected = summed * expert.scale
                # Charge one truncation per dot step and one rounding for each scale and the FMA.
                sigma = ((q.double().abs() @ w.abs()) * scales.double().unsqueeze(-1)).sum(0) * expert.scale
                error = (fb.gamma(k + split + 2, fb.U_ACC) + fb.gamma(4, fb.U32)) * sigma
                assert ((external.double() - expected).abs() <=
                        error + 0.5 * fb.bf16_ulp(expected.abs().double() + error)).all()
                muted = scales.clone()
                muted[1].zero_()
                rf.dense_forward_t2(role, q, muted, external, counter)
                high_only = torch.empty_like(external)
                rf.dense_forward(role, q[0], scales[0], high_only, counter)
                assert torch.equal(high_only.view(torch.int16), external.view(torch.int16))
                assert (result != external).any(dim=1).all()


def test_refuse_invalid_packed_operands(library):
    cpu = SimpleNamespace(family="e4m3", device=torch.device("cpu"))
    assert "CUDA" in rf.fused_dense_window_supported(cpu, two_term=True)
    require_cuda()
    _, bundle = _role("e4m3", quantizer=None)
    role = rf.prepare_dense_role(bundle, two_term=True)
    x = torch.zeros(2, role.cols, device="cuda", dtype=torch.bfloat16)
    q, scales = rf.quantize_e4m3_two_term_packed(x, library=library)
    out = x.new_empty((2, role.rows))
    for bad_q, bad_scales in ((q[0], scales), (q, scales.T), (q.bfloat16(), scales),
                              (q, scales.cpu()), (q[:, :1], scales)):
        with pytest.raises((ValueError, RuntimeError)):
            rf.dense_forward_roles_t2([role], bad_q, bad_scales, out)
    with pytest.raises((ValueError, RuntimeError), match="executed"):
        rf.dense_forward_roles_t2([role], q, scales, out, executed=scales)
