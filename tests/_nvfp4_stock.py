"""Stock W4A4 reference for dense and vocabulary projections."""
import torch


def stock_w4a4_product(x, gscale, packed, scale, epilogue):
    """Apply vLLM's FP4 activation quantizer and the stock block-scaled GEMM.

    A hand-written quantizer disagrees with the vLLM op at 172 midpoints
    on the fused QKV fixture (experiments/a4_fused_discriminator.py).
    """
    from tessera.serving.nvfp4_route import blocked_scales

    a_q, a_s = torch.ops._C.scaled_fp4_quant(x.contiguous(), gscale, True)
    a_q = a_q.view(torch.float4_e2m1fn_x2)
    a_s = a_s.view(torch.uint8).view(torch.float8_e4m3fn).contiguous()
    b_q = packed.to("cuda").view(torch.float4_e2m1fn_x2)
    b_s = blocked_scales(scale.to("cuda").view(torch.uint8).view(torch.float8_e4m3fn))
    try:
        ref = torch._scaled_mm(a_q, b_q.t(), scale_a=a_s, scale_b=b_s,
                               out_dtype=torch.float32)
    except RuntimeError:
        ref = torch._scaled_mm(a_q, b_q.t(), scale_a=a_s, scale_b=b_s,
                               out_dtype=torch.bfloat16).to(torch.float32)
    return (ref * epilogue).to(torch.bfloat16)
