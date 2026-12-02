"""The fused mHC kernel is bitwise equal to the stock split-k sequence (#783).

Needs a CUDA device, the serving image's vLLM (its TileLang mHC kernels and
DeepGEMM) and the toolchain to build ``csrc/mhc_fused.cu``.  Random projections
here; the served checkpoint's own layers, adversarial rows and the timing are
``experiments/mhc/mhc_fused_probe.py``.
"""
from __future__ import annotations

import importlib.util
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

CUDA = torch.cuda.is_available()
VLLM = importlib.util.find_spec("vllm") is not None
pytestmark = pytest.mark.skipif(not CUDA, reason="needs a CUDA device")

RMS_EPS, HC_EPS, POST_MULT, SINKHORN = 1e-5, 1e-6, 2.0, 20


@pytest.fixture(scope="module")
def stack():
    if not VLLM:
        pytest.skip("needs vLLM's stock mHC kernels (the serving image)")
    import vllm.model_executor.kernels.mhc.tilelang_kernels as tk
    from vllm.model_executor.kernels.mhc.tilelang import mhc_fused_post_pre_tilelang
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    from tessera.serving import mhc_fusion as mf

    if not is_deep_gemm_supported():
        pytest.skip("DeepGEMM unsupported here: the stock pre-norm GEMM is another kernel")
    return SimpleStack(tk, mhc_fused_post_pre_tilelang, mf, mf.library())


class SimpleStack:
    def __init__(self, tk, stock, mf, lib):
        self.tk, self.stock, self.mf, self.lib = tk, stock, mf, lib


class _Forced:
    def __init__(self, tk, full):
        self.tk, self.orig, self.full = tk, tk.compute_num_split, full

    def __enter__(self):
        self.tk.compute_num_split = lambda bk, k, g: self.orig(bk, k, -(-self.full // 64))

    def __exit__(self, *exc):
        self.tk.compute_num_split = self.orig


def _inputs(tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, 4096, device="cuda", generator=g).bfloat16()
    res = torch.randn(tokens, 4, 4096, device="cuda", generator=g).bfloat16()
    post = torch.rand(tokens, 4, 1, device="cuda", generator=g) * POST_MULT
    comb = torch.softmax(torch.randn(tokens, 4, 4, device="cuda", generator=g), -1)
    fn = torch.randn(24, 16384, device="cuda", generator=g) * 0.01
    scale = torch.rand(3, device="cuda", generator=g)
    base = torch.randn(24, device="cuda", generator=g) * 0.1
    norm = (torch.rand(4096, device="cuda", generator=g) + 0.5).bfloat16()
    return x, res, post, comb, fn, scale, base, norm


def test_wrapped_negative_view_x_preserves_sign(stack):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mhc import MHCFusedPostPreOp
    from vllm.models.glm5next.common.model import Glm5NextDecoderLayer
    from vllm.utils import deep_gemm

    with set_current_vllm_config(VllmConfig()):
        op = MHCFusedPostPreOp()
    assert op._forward_method.__func__ is MHCFusedPostPreOp.forward_cuda
    layer = SimpleNamespace(mhc_fused_post_pre_op=op, rms_norm_eps=RMS_EPS, hc_eps=HC_EPS,
                            mhc_post_mult_value=POST_MULT, mhc_sinkhorn_iterations=SINKHORN)
    x, res, post, comb, fn, scale, base, norm = _inputs(2048, 2112)
    x.fill_(1)
    res.zero_()
    post.fill_(1)
    assert stack.mf.decline_reason(x, res, post, comb, fn, scale, base, SINKHORN, norm,
                                   stack.tk, deep_gemm) is None
    wrapped = stack.mf.make_hc_fused_post_pre(Glm5NextDecoderLayer.hc_fused_post_pre, MHCFusedPostPreOp,
                                              lambda: stack.lib, stack.tk, deep_gemm)
    residual, *_ = wrapped(layer, torch._neg_view(x), res, post, comb, fn, scale, base, norm, RMS_EPS)
    torch.testing.assert_close(residual, torch.full_like(residual, -1), rtol=0, atol=0)


@pytest.mark.parametrize("field", ["x", "clocks"])
def test_direct_launch_refuses_negative_view(field):
    from tessera.serving import mhc_fusion as mf

    x, res, post, comb, fn, scale, base, norm = _inputs(1, 2112)
    x.fill_(1)
    res.zero_()
    post.fill_(1)
    clocks = torch.zeros(5, device="cuda", dtype=torch.int64)
    if field == "x":
        x = torch._neg_view(x)
    else:
        clocks = torch._neg_view(clocks)
    kernels = SimpleNamespace(compute_num_split=lambda *_: 1)
    with pytest.raises(ValueError, match="negative view"):
        mf.fused_post_pre(mf.library(), kernels, x, res, post, comb, fn, scale, base,
                          RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINKHORN, norm, RMS_EPS, clocks=clocks)
    assert torch.all(clocks == 0)


@pytest.mark.parametrize("tokens,full_batch", [(33, 33), (1024, 2048), (2048, 2048), (2049, 2049)])
@pytest.mark.parametrize("projection_values", ["float32", "tf32_halfway"])
def test_fused_equals_stock_bitwise(stack, tokens, full_batch, projection_values, monkeypatch):
    x, res, post, comb, fn, scale, base, norm = _inputs(tokens, tokens + full_batch)
    if projection_values == "tf32_halfway":
        # Exercise both retained-mantissa parities and signs at TF32 ties.
        fn.view(torch.int32).bitwise_and_(~0x1fff).bitwise_or_(0x1000)
    compare = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                "experiments/mhc/mhc_probe.py"))["compare"]
    workspaces = {}
    empty = torch.empty

    def retain_workspace(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        if tensor.dtype == torch.float32 and tensor.ndim == 3 and tensor.shape[-1] == 24:
            workspaces["projection"] = tensor
        elif tensor.dtype == torch.float32 and tensor.ndim == 2 and tensor.shape[-1] == tokens:
            workspaces["squared_sum"] = tensor
        return tensor

    with _Forced(stack.tk, full_batch):
        ref = stack.stock(x, res, post, comb, fn, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT,
                          SINKHORN, 1, 1, norm_weight=norm, norm_eps=RMS_EPS)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", retain_workspace)
            got = stack.mf.fused_post_pre(stack.lib, stack.tk, x, res, post, comb, fn, scale, base, RMS_EPS,
                                          HC_EPS, HC_EPS, POST_MULT, SINKHORN, norm, RMS_EPS)
        from vllm.model_executor.kernels.mhc.tilelang import _hc_prenorm_gemm_outputs
        projection, squared_sum = _hc_prenorm_gemm_outputs(
            ref[0].view(tokens, -1), fn, hidden_size=4096, hc_mult=4)
    checks = {name: compare(a, b) for name, a, b in
              zip(("residual", "post_mix", "comb_mix", "layer_input"), got, ref)}
    checks["projection"] = compare(workspaces["projection"], projection)
    checks["squared_sum"] = compare(workspaces["squared_sum"], squared_sum)
    failures = {name: result for name, result in checks.items() if not result["equal"]}
    assert not failures, repr(failures)
