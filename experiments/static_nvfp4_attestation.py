"""Measure the vLLM static NVFP4 probe groups in logical code and scale order."""
from tessera.serving.activation_attestation import bf16_value


#: The cuBLAS scale plane is tiled 128 rows deep, so a probe matrix is padded
#: to a whole tile.  The padding rows are copies of the first probe and the
#: generator checks they decode identically, which is a free proof that the
#: de-swizzle below put every group back where it came from.
ROW_TILE = 128


def _decode(packed, blocked, rows, columns):
    """Raw E2M1 nibbles and raw UE4M3 block-scale bytes out of the native layout.

    The permutation is asked of the route's own ``blocked_scales`` rather than
    restated here -- the same move ``experiments/bench_native_operator.py``
    ``represented_native_input`` makes, for the same reason: the swizzle is the
    hardware's layout and this file may not own a second copy of it.  An
    unswizzled plane is silently miscomputed by ``_scaled_mm`` (67-70 %), so a
    decode that guessed would be the 2026-08-17 failure again.
    """
    import torch
    from tessera.serving.nvfp4_route import GROUP_SIZE, blocked_scales

    groups = columns // GROUP_SIZE
    ids = torch.arange(1, rows * groups + 1, device=packed.device).reshape(rows, groups)
    permutation = blocked_scales(ids)
    valid = permutation > 0
    if int(valid.sum()) != rows * groups:
        raise ValueError("the scale-plane round trip does not cover every group")
    flat = blocked.reshape(-1).view(torch.uint8)
    stored = torch.empty(ids.numel(), dtype=torch.uint8, device=packed.device)
    stored[permutation[valid] - 1] = flat[valid]
    # The inverse must actually be the inverse: re-swizzling the recovered
    # plane has to reproduce the bytes the kernel wrote, at every valid slot.
    again = blocked_scales(stored.reshape(rows, groups).view(torch.float8_e4m3fn))
    if not bool((again.view(torch.uint8)[valid] == flat[valid]).all()):
        raise ValueError("the recovered scale plane does not re-swizzle to the kernel's")
    bytes_ = packed.view(torch.uint8).reshape(rows, columns // 2)
    codes = torch.stack((bytes_ & 15, bytes_ >> 4), dim=-1).reshape(rows, columns)
    return codes.to(torch.int64).cpu().tolist(), stored.reshape(rows, groups).cpu().tolist()


def _run_probes(probes):
    """One kernel call per distinct global scale; one probe per matrix row."""
    import torch
    from tessera.serving import native_ops

    # ``has_fp4_quant`` rather than ``require_native_fp4_quant``: the latter
    # also asks the packaged contract whether this PLATFORM is backed, and the
    # packaged contract is what this script writes.  The generator needs the
    # operator to exist, not the lane to be admitted -- and a serving
    # admission decided by a table that does not exist yet is a bootstrap this
    # script would never escape.  Import the namespace the same way the route
    # does, then probe it by name.
    native_ops._load_native_ops("activation quantizer attestation")
    if not native_ops.has_fp4_quant():
        raise SystemExit(
            "this build registers no torch.ops._C.scaled_fp4_quant; the fp4 "
            "activation quantizer cannot be attested from a runtime that does "
            "not carry it")
    results = {}
    scales = sorted({p.global_scale for p in probes})
    for scale in scales:
        rows = [p for p in probes if p.global_scale == scale]
        values = [[bf16_value(b) for b in p.input_bits] for p in rows]
        padded = values + [values[0]] * (-len(values) % ROW_TILE)
        x = torch.tensor(padded, dtype=torch.bfloat16, device="cuda").contiguous()
        g = torch.tensor([scale], dtype=torch.float32, device="cuda")
        packed, blocked = native_ops.native_fp4_quant(x, g)
        codes, stored = _decode(packed, blocked, x.shape[0], x.shape[1])
        for index in range(len(values), len(padded)):
            if codes[index] != codes[0] or stored[index] != stored[0]:
                raise ValueError("a repeated padding row decoded differently from its original")
        for index, probe in enumerate(rows):
            if len(stored[index]) != 1:
                raise ValueError("one probe row must be exactly one NVFP4 group")
            results[probe.identifier] = {
                **probe.as_json(),
                "stored_scale": int(stored[index][0]),
                "codes": [int(c) for c in codes[index]],
            }
    return [results[p.identifier] for p in probes]
