"""Group-16 NVFP4 residual terms for one 16-row Blackwell MMA tile."""
from functools import cache
from pathlib import Path

import torch

from .alphabet import E2M1_VALUES
from .serving.backend import offload_flags, probed_platform_token

_PEAK = 6 * torch.finfo(torch.float8_e4m3fn).max
_CAPACITIES = (16, 8, 4, 4)
_FP32_MAX = torch.finfo(torch.float32).max


def _terms(num_terms):
    if type(num_terms) is not int or num_terms not in (1, 2, 3, 4):
        raise ValueError("num_terms must be 1, 2, 3 or 4")


def packed_terms(num_terms, routes):
    """Return the term count that fits one tile at this expert's route count."""
    _terms(num_terms)
    return num_terms if routes <= _CAPACITIES[num_terms - 1] else 1


def _input(x, num_terms):
    _terms(num_terms)
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("x must be a nonempty 2-D tensor")
    if x.shape[1] % 64:
        raise ValueError("x width K must be a multiple of 64")
    if not x.is_contiguous() or not x.is_floating_point():
        raise ValueError("x must be contiguous and floating point")


def _padding(is_padding, rows, device):
    if is_padding is None:
        return None
    if (not isinstance(is_padding, torch.Tensor) or is_padding.ndim != 1
            or is_padding.shape[0] != rows or is_padding.dtype != torch.bool
            or not is_padding.is_contiguous() or is_padding.device != device):
        raise ValueError("is_padding must be a contiguous bool tensor of shape [rows] on the x device")
    return is_padding


def _activation(activation):
    if activation != "silu":
        raise ValueError(f"unsupported activation {activation!r}; only 'silu' is supported")


def quantize_nvfp4_multi_term(x, num_terms):
    """Encode FP32 residuals. Each positive global is a quantization multiplier.

    Store 1 for a zero row or a row whose FP32 dequantization scale rounds to zero.
    Cap an unrepresentable inverse scale at the largest finite FP32 value.
    """
    _input(x, num_terms)
    rem = x.float().reshape(x.shape[0], -1, 16)
    if not rem.isfinite().all():
        raise ValueError("x must be finite in FP32")
    levels = torch.tensor(E2M1_VALUES, device=x.device, dtype=torch.float32)
    mid = (levels[:7] + levels[1:8]) / 2
    q, sf, a_global = [], [], []
    for _ in range(num_terms):
        groups = rem.abs().amax(-1)
        peak = groups.amax(-1).double()
        active = (peak / _PEAK).float() != 0
        a = torch.where(active, (_PEAK / peak).clamp_max(_FP32_MAX).float(), 1.)
        scale = ((groups.double() / 6).float() * a[:, None]).clamp_max(448)
        sf8 = scale.to(torch.float8_e4m3fn)
        s = sf8.float().unsqueeze(-1)
        v = rem * a[:, None, None] / torch.where(s == 0, 1., s)
        mag = v.abs()
        code = torch.bucketize(mag, mid)
        code += ((code % 2 == 1) & (mag == mid[code.clamp_max(6)])).long()
        code = torch.where(s != 0, code | (v.signbit().long() << 3), 0).byte()
        row = code.view_as(x)
        q.append(row[:, ::2] | (row[:, 1::2] << 4))
        sf.append(sf8.view(torch.uint8))
        a_global.append(a)
        decoded = levels[code.long()] * s / a[:, None, None]
        rem = rem - decoded.clamp(-_FP32_MAX, _FP32_MAX)
    return torch.stack(q), torch.stack(sf), torch.stack(a_global)


def _decode(q, sf, dtype):
    table = torch.tensor(E2M1_VALUES, device=q.device, dtype=dtype)
    codes = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
    blocks = table[codes.long()].unflatten(-1, (-1, 16))
    return (blocks * sf.view(torch.float8_e4m3fn).to(dtype).unsqueeze(-1)).flatten(-2)


def dequantize_nvfp4_multi_term(q, sf, a_global, *, dtype=torch.float32):
    """Decode each term at the specified precision and sum across terms."""
    if q.ndim != 3 or q.shape[-1] % 32 or not all(q.shape):
        raise ValueError("q must have shape [terms, rows, K/2] for nonempty 64-wide tiles")
    _terms(q.shape[0])
    if (sf.shape != (*q.shape[:2], q.shape[-1] // 8) or a_global.shape != q.shape[:2]
            or q.dtype != torch.uint8 or sf.dtype != torch.uint8 or a_global.dtype != torch.float32):
        raise ValueError("q, sf or a_global has an invalid shape or dtype")
    decoded = _decode(q, sf, dtype) / a_global.to(dtype).unsqueeze(-1)
    return decoded.clamp(-torch.finfo(dtype).max, torch.finfo(dtype).max).sum(0)


def _extension(device=None):
    token = probed_platform_token(device, torch)
    if token not in ("sm_120", "sm_121"):
        raise ValueError(f"{token} cannot run multi-term NVFP4. It requires sm_120a or sm_121a")
    return _load(token)


@cache
def _load(token):
    from torch.utils.cpp_extension import load

    suffix = "" if token == "sm_121" else "_sm120"
    name = f"tessera_multi_term_nvfp4{suffix}"
    return load(name, [str(Path(__file__).parent / "serving/csrc/multi_term_nvfp4.cu")],
                extra_cuda_cflags=["-O3", "--fmad=false",
                                   *(f"-DROUTES_T{t}={routes}" for t, routes in enumerate(_CAPACITIES, 1)),
                                   *offload_flags(token, joined=True, arch_specific=True)])


def quantize_nvfp4_multi_term_cuda(x, num_terms):
    """Read each BF16 element once. Checks finiteness on each launch."""
    _input(x, num_terms)
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("x must be CUDA BF16")
    return _extension(x.device).quantize(x, num_terms)


def _weights(weight, name="weight"):
    if not isinstance(weight, tuple) or len(weight) != 3:
        raise ValueError(f"{name} must be a (codes, scales, global_scale) tuple")
    q, sf, global_scale = weight
    if q.ndim not in (2, 3) or sf.shape != (*q.shape[:-1], q.shape[-1] // 8):
        raise ValueError(f"{name} needs [N,K/2] or [experts,N,K/2] codes and group-16 scales")
    # Accept a stock scalar, one multiplier per expert, or one per weight row.
    if q.ndim == 3 and global_scale.shape == q.shape[:1]:
        global_scale = global_scale[:, None]
    try:
        expanded = global_scale.expand(q.shape[:-1])
    except RuntimeError as exc:
        raise ValueError(f"{name} global_scale shape {tuple(global_scale.shape)} is incompatible") from exc
    return q, sf, expanded


def dequantize_nvfp4_weight(weight, *, dtype=torch.float64):
    """Decode row-major stock weight bytes and apply the FP32 weight multiplier."""
    q, sf, wg = _weights(weight)
    return _decode(q, sf, dtype) * wg.to(dtype).unsqueeze(-1)


def round_fp64_to_bf16(value):
    """Round an FP64 reference directly, including values beside a BF16 midpoint."""
    if value.dtype != torch.float64:
        raise ValueError("value must be FP64")
    f32 = value.float()
    midpoint = (f32.contiguous().view(torch.int32) & 0xffff) == 0x8000
    rounded = f32.double()
    direction = torch.where(value > rounded, torch.inf, -torch.inf).to(torch.float32)
    corrected = torch.where(midpoint & (value != rounded), torch.nextafter(f32, direction), f32)
    return corrected.bfloat16()


def nvfp4_multi_term_oracle(activation, weight):
    """Multiply the decoded operands in FP64. Use the same route capacity as the MMA."""
    q, sf, wg = _weights(weight)
    experts, n = (1, q.shape[0]) if q.ndim == 2 else q.shape[:2]
    t, rows = activation[0].shape[:2]
    used = packed_terms(t, rows // experts)
    aq, asf, ag = activation
    w = _decode(q, sf, torch.float64).reshape(experts, n, -1)
    wg_f64 = wg.to(torch.float64).reshape(experts, 1, n)
    y = torch.zeros((experts, rows // experts, n), dtype=torch.float64, device=q.device)
    for term in range(used):
        x = _decode(aq[term], asf[term], torch.float64).reshape(experts, -1, w.shape[-1])
        inv_a = (1.0 / ag[term].to(torch.float64)).reshape(experts, -1, 1)
        y = y + (x @ w.transpose(1, 2)) * wg_f64 * inv_a
    return y[0] if q.ndim == 2 else y


def nvfp4_multi_term_gemm(activation, weight):
    """Apply one dense weight or one weight per expert to equally sized route buckets.

    Flatten expert-major activation rows before quantization. Supply row-major scale bytes
    and an FP32 weight dequantization multiplier.
    """
    q, sf, wg = _weights(weight)
    experts = q.shape[0] if q.ndim == 3 else 1
    if experts < 1 or activation[0].shape[1] % experts:
        raise ValueError("activation rows must fill equal nonempty expert buckets")
    used = packed_terms(activation[0].shape[0], activation[0].shape[1] // experts)
    return _extension(q.device).gemm(*activation, q, sf, wg, used)


def _call_counter(call_counter, device):
    if call_counter is None:
        return None
    if (not isinstance(call_counter, torch.Tensor) or call_counter.ndim != 1
            or call_counter.shape[0] != 4 or call_counter.dtype != torch.int64
            or not call_counter.is_contiguous() or call_counter.device != device):
        raise ValueError("call_counter must be a contiguous int64 tensor of shape [4] on the x device")
    return call_counter


def _validate_routed_moe(
    x, topk_ids, topk_weights, w13, w2, num_terms, *,
    is_padding=None, activation="silu", call_counter=None,
):
    _activation(activation)
    _input(x, num_terms)
    m, k = x.shape
    if m > 65535:
        raise ValueError("m must be <= 65535")
    pad = _padding(is_padding, m, x.device)
    counter = _call_counter(call_counter, x.device)
    if (topk_ids.ndim != 2 or topk_ids.shape[0] != m or topk_ids.shape[1] < 1
            or topk_ids.dtype not in (torch.int32, torch.int64) or not topk_ids.is_contiguous()
            or topk_ids.device != x.device):
        raise ValueError("topk_ids must be contiguous int32/int64 of shape [M, top_k] on the x device")
    if (topk_weights.shape != topk_ids.shape
            or topk_weights.dtype not in (torch.float32, torch.bfloat16)
            or not topk_weights.is_contiguous() or topk_weights.device != x.device):
        raise ValueError("topk_weights must be contiguous float32/bf16 matching topk_ids on the x device")
    w13_q, w13_sf, w13_wg = _weights(w13, "w13")
    w2_q, w2_sf, w2_wg = _weights(w2, "w2")
    if w13_q.ndim != 3 or w13_q.shape[2] != k // 2 or w13_q.shape[1] % 2 != 0:
        raise ValueError("w13 must have shape [experts, 2*N, K/2]")
    experts, n = w13_q.shape[0], w13_q.shape[1] // 2
    if n <= 0 or n % 64 != 0:
        raise ValueError("w13 intermediate width N must be a positive multiple of 64")
    if w2_q.ndim != 3 or w2_q.shape != (experts, k, n // 2):
        raise ValueError("w2 must have shape [experts, K, N/2]")
    return (w13_q, w13_sf, w13_wg), (w2_q, w2_sf, w2_wg), pad, counter


def nvfp4_multi_term_routed_moe_reference(
    x, topk_ids, topk_weights, w13, w2, num_terms, *,
    is_padding=None, activation="silu", call_counter=None,
):
    """Exact CPU/GPU reference for GPU-routed multi-term NVFP4 MoE with FP32 weighted sum."""
    w13_norm, w2_norm, pad, counter = _validate_routed_moe(
        x, topk_ids, topk_weights, w13, w2, num_terms,
        is_padding=is_padding, activation=activation, call_counter=call_counter,
    )
    m, k = x.shape
    top_k = topk_ids.shape[1]
    experts = w13_norm[0].shape[0]
    out = torch.zeros((m, k), dtype=torch.bfloat16, device=x.device)
    pad_list = pad.cpu().tolist() if pad is not None else [False] * m
    ids_list = topk_ids.cpu().tolist()
    weights = topk_weights.float()
    active_tokens = 0
    for row in range(m):
        if pad_list[row]:
            continue
        active_tokens += 1
        px = quantize_nvfp4_multi_term(x[row:row + 1], num_terms)
        acc = torch.zeros(k, dtype=torch.float32, device=x.device)
        for slot in range(top_k):
            e = ids_list[row][slot]
            if e < 0 or e >= experts:
                raise ValueError(f"topk_ids entry {e} out of range [0, {experts})")
            gu = round_fp64_to_bf16(nvfp4_multi_term_oracle(px, tuple(p[e] for p in w13_norm)))
            gate, up = gu.chunk(2, dim=-1)
            gf, uf = gate.float(), up.float()
            inter = (gf / (1.0 + torch.exp(-gf)) * uf).bfloat16()
            pi = quantize_nvfp4_multi_term(inter, num_terms)
            y = round_fp64_to_bf16(nvfp4_multi_term_oracle(pi, tuple(p[e] for p in w2_norm)))
            acc = acc + weights[row, slot] * y[0].float()
        out[row] = acc.bfloat16()
    if counter is not None:
        if active_tokens > 0:
            counter[0] += 1
            counter[1] += active_tokens
            counter[2] += active_tokens * num_terms
        else:
            counter[3] += 1
    return out


def nvfp4_multi_term_routed_moe(
    x, topk_ids, topk_weights, w13, w2, num_terms, *,
    is_padding=None, activation="silu", call_counter=None, stage_counter=None,
):
    """Run zero-sync, CUDA-graph-capturable GPU-routed multi-term NVFP4 MoE on SM120a/SM121a.

    All routes execute all `num_terms` terms for `1 <= M <= 65535`: small decode batches chunk
    per-expert routes at `capacity(num_terms)`, and prefill batches with `num_terms <= 2` dispatch
    statically to grouped prefill kernels packing up to `12 * capacity(num_terms)` routes per
    expert group to reuse streamed weights across multi-chunk tiles. When `K % 256 == 0`,
    `N % 256 == 0`, all four weight planes are 16-byte aligned, and
    `2 * M * top_k >= experts * capacity(num_terms)`, `routed_proj_grouped_bk256` executes a
    `BK=256` `ldmatrix.x4` pipeline with fused in-register `w13` SwiGLU, directed-rounding
    interval `T=2` epilogue, vectorized `quantize_vec8`, contiguous expert-sorted `route_out`, and
    vectorized `reduce_topk_inv_vec8`; narrower 128-multiple shapes (`K % 128 == 0`, `N % 128 == 0`,
    16-byte-aligned code planes, `2 * M * top_k > experts * capacity(num_terms)`) fall back to
    `routed_proj_grouped`.
    When `is_padding` is given, active (`False`) rows remain fail-closed on nonfinite activations
    while padded (`True`) rows are skipped and zeroed in the output.
    When `call_counter` (`int64[4]` on `x.device`) is given, the GPU reducer atomically updates
    `[active_calls, active_tokens, active_token_terms, all_padded_calls]` inside both eager and
    CUDA-graph replays. For T2, stage_counter collects executed logical routes in
    [w13_hi, w13_lo, w2_hi, w2_lo] in the projection epilogues.
    """
    w13_norm, w2_norm, pad, counter = _validate_routed_moe(
        x, topk_ids, topk_weights, w13, w2, num_terms,
        is_padding=is_padding, activation=activation, call_counter=call_counter,
    )
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("x must be CUDA BF16")
    pad_arg = pad if pad is not None else torch.empty(0, dtype=torch.bool, device=x.device)
    counter_arg = counter if counter is not None else torch.empty(0, dtype=torch.int64, device=x.device)
    return _extension(x.device).routed_moe(
        x, topk_ids, topk_weights,
        w13_norm[0], w13_norm[1].view(torch.uint8), w13_norm[2],
        w2_norm[0], w2_norm[1].view(torch.uint8), w2_norm[2],
        num_terms, pad_arg, counter_arg, stage_counter,
    )
