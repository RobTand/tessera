"""Measure native activation row terms across dispatch and padding boundaries."""
import hashlib
from pathlib import Path

from tessera.metadata import NVFP4_T2
from tessera.serving.activation_attestation import (
    ROW_TERM_OPS, _row_inputs, check_term_rows, published_placements, row_term_probes,
)


def _placements(rows):
    """Exercise each split and both sides of the route and vector dispatch boundaries."""
    order = tuple(rows)
    batches = {"ordered": order, "reversed": order[::-1]}
    for cut in (1, 4):
        batches[f"before_{cut}"], batches[f"after_{cut}"] = order[:cut], order[cut:]
    for n in (4, 5, 8, 9, 32, 33):
        for offset in range(0, len(order), n):
            batches[f"m{n}_{offset}"] = tuple(order[(i + offset) % len(order)] for i in range(n))
    for label, batch in {**{row: (row,) for row in rows}, **batches}.items():
        yield label, batch
        yield label + "_leading", (None, *batch)
        yield label + "_trailing", (*batch, None)
        yield "padded" if label == "ordered" else label + "_padded", (None, *batch, None)


def _masked_routed(x, active):
    """Send masked NaNs through the routed entry. Compare with the same active inputs alone."""
    import torch
    from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe

    def weight(n, k):
        return (torch.full((1, n, k // 2), 0x22, device=x.device, dtype=torch.uint8),
                torch.full((1, n, k // 16), 0x38, device=x.device, dtype=torch.uint8),
                torch.ones(1, device=x.device))

    m, k = x.shape
    w13, w2 = weight(128, k), weight(k, 64)
    ids = torch.zeros((m, 1), device=x.device, dtype=torch.int32)
    weights = torch.ones_like(ids, dtype=torch.float32)
    mask = torch.tensor(active, device=x.device)
    baseline = nvfp4_multi_term_routed_moe(x[mask], ids[mask], weights[mask], w13, w2, 2)
    padded = nvfp4_multi_term_routed_moe(x.masked_fill(~mask[:, None], float("nan")),
                                         ids, weights, w13, w2, 2, is_padding=~mask)
    if not torch.equal(padded[mask].view(torch.int16), baseline.view(torch.int16)) or padded[~mask].count_nonzero():
        raise ValueError("NVFP4 routed padding changed an active output or retained a padded output")


def measure_row_terms(name, width, backend, op, lib, quantize):
    """Measure all placements and publish single rows and two reference batches."""
    import torch

    nvfp4 = name == NVFP4_T2
    with Path(lib.__file__).open("rb") as binary:
        build = "sha256:" + hashlib.file_digest(binary, "sha256").hexdigest()
    rows = row_term_probes(name, width)
    pad = (0,) * width
    inputs = {key: torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16).cuda()
              for key, bits in {**rows, None: pad}.items()}
    publish = published_placements(rows)
    vectors, singles = [], {}
    for ident, labels in _placements(rows):
        x = torch.stack([inputs[key] for key in labels])
        if nvfp4:
            codes, groups, scales = quantize(x, 2)
            if ident == "padded":
                _masked_routed(x, [key is not None for key in labels])
        else:
            sentinel = None in labels
            codes, scales = quantize(x, pad_zero_row=sentinel)
            if sentinel:
                if codes.shape[1] != len(x) + 1 or codes[:, -1].view(torch.uint8).count_nonzero():
                    raise ValueError(f"{ident}: invalid FP8 padding sentinel")
                codes = codes[:, :-1]
        terms = []
        for t in range(2):
            term = {"codes_hex": codes[t].view(torch.uint8).cpu().numpy().tobytes().hex(),
                    "row_scale_f32_bits": [f"{bits & 0xffffffff:08x}"
                                           for bits in scales[t].view(torch.int32).tolist()]}
            if nvfp4:
                term["group_scales_hex"] = groups[t].cpu().numpy().tobytes().hex()
            terms.append(term)
        if ident in rows:
            singles[ident] = terms
        check_term_rows(terms, labels, singles, f"{name}/{width}/{ident}")
        if ident in publish:
            vectors.append({"kind": "row_terms_v1", "id": ident, **_row_inputs(labels, rows, width),
                            "backend": backend, "op": op, "kernel_build": build,
                            "terms": terms})
    return vectors


def cuda_row_term_vectors(name, width=64):
    import torch
    from tessera import multi_term_nvfp4, two_term_fp8_cuda

    if name == NVFP4_T2:
        lib = multi_term_nvfp4._extension(torch.cuda.current_device())
        quantize = multi_term_nvfp4.quantize_nvfp4_multi_term_cuda
    else:
        lib = two_term_fp8_cuda._ext()
        quantize = two_term_fp8_cuda.quantize_e4m3_two_term_packed
    return measure_row_terms(name, width, "cuda", ROW_TERM_OPS.get(name), lib, quantize)
