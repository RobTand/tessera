"""Generate ``runtime_contract.json``'s ``activation_quantizers`` block (#484).

The static NVFP4 probes measure vLLM's group quantizer. The row-term probes
measure the two native terms in logical byte order. Each row-term vector
identifies the CUDA entry point and the SHA-256 of its loaded shared library.

Run it in the image the platform's cells attest, with a GPU:

    python3 experiments/attest_activation_quantizer.py emit \\
        --platform sm_121 --image <the platform's serve_image digest> \\
        --out activation_quantizers.json
    python3 experiments/attest_activation_quantizer.py verify \\
        --platform sm_121                      # against the packaged contract

``verify`` is the check that the packaged table is still this runtime's
answer; it is what re-runs when the pinned vLLM moves.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera.serving.activation_attestation import (  # noqa: E402
    ACTIVATION_QUANTIZER_SCHEMA, ACTIVATION_QUANTIZER_V3_SCHEMA,
    ROW_TERM_OPS, _row_inputs, check_term_rows, published_placements, row_term_probes,
    PROBES,
    validate_attestation,
)

from tessera.metadata import NVFP4_T2  # noqa: E402

#: This script's own repository path, which the block publishes so a reader
#: knows what to re-run.  Relative, because the packaged document may not name
#: a path only one fleet can open (``tests/test_contract_is_portable.py``).
GENERATOR = "experiments/attest_activation_quantizer.py"

#: Which operator answers for each activation contract.  The route module is
#: the owner of that binding; this is the contract-name half of it.
OPERATORS = {
    "e2m1_group16_ue4m3_static": {
        "op": "torch.ops._C.scaled_fp4_quant",
        "unit": "group", "unit_length": 16, "grid": "E2M1",
        "block_scale": "UE4M3", "global_scale": "static_per_module",
    },
}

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


def row_term_vectors(name, width=64):
    """Measure all placements, then publish single rows and two reference batches."""
    import torch
    from tessera import multi_term_nvfp4, two_term_fp8_cuda

    nvfp4 = name == NVFP4_T2
    lib = multi_term_nvfp4._extension(torch.cuda.current_device()) if nvfp4 else two_term_fp8_cuda._ext()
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
            codes, groups, scales = multi_term_nvfp4.quantize_nvfp4_multi_term_cuda(x, 2)
            if ident == "padded":
                _masked_routed(x, [key is not None for key in labels])
        else:
            sentinel = None in labels
            codes, scales = two_term_fp8_cuda.quantize_e4m3_two_term_packed(x, pad_zero_row=sentinel)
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
                            "backend": "cuda", "op": ROW_TERM_OPS[name], "kernel_build": build,
                            "terms": terms})
    return vectors


def _generated(image):
    import torch

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True).splitlines()[0].strip()
    import importlib.metadata
    with (Path(__file__).resolve().parents[1] / GENERATOR).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "image": image,
        "vllm": importlib.metadata.version("vllm"),
        "torch": torch.__version__,
        "device": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "driver": driver,
        "generator_sha256": digest,
    }


def _block(platform, image, contract_name):
    from tessera.serving.backend import probed_platform_token
    measured = probed_platform_token()
    if platform != measured:
        raise ValueError(f"requested platform {platform!r}, measured {measured!r}")
    if contract_name in ROW_TERM_OPS:
        schema = ACTIVATION_QUANTIZER_V3_SCHEMA
        contract = {"vectors": row_term_vectors(contract_name)}
    else:
        from static_nvfp4_attestation import _run_probes
        schema = ACTIVATION_QUANTIZER_SCHEMA
        contract = {**OPERATORS[contract_name], "vectors": _run_probes(PROBES)}
    return {"schema": schema, "generator": GENERATOR,
            "platforms": {platform: {"generated": _generated(image),
                                     "contracts": {contract_name: contract}}}}


def _packaged():
    """The packaged document's BYTES, not a validated contract.

    ``load_serving_contract`` validates, and validation now requires the very
    block this script produces, so going through it would make the first table
    unbuildable.  The generator reads the lane table it needs and hands its own
    output to ``validate_activation_quantizers`` directly.
    """
    from tessera.serving.contract import contract_path
    return json.loads(contract_path().read_text())


def _lane_facts(contract):
    lane = contract["lane_eligibility"]
    served = {}
    for cell in lane["cells"]:
        served.setdefault(cell["platform"], set()).add(cell["activation_contract"])
    return sorted(lane["platforms"]), served


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("emit", "verify"):
        one = sub.add_parser(name)
        one.add_argument("--platform", required=True)
        one.add_argument("--contract", default="e2m1_group16_ue4m3_static")
        one.add_argument("--image",
                         help="the attestation this run checks (verify) or writes "
                              "(emit). Emit requires it: a table without the image "
                              "it was taken under is an assertion again. Verify "
                              "defaults to every attestation the platform "
                              "publishes and passes when this runtime reproduces "
                              "any one of them.")
        if name == "emit":
            one.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.contract not in OPERATORS and args.contract not in ROW_TERM_OPS:
        parser.error(f"no operator is bound to activation contract {args.contract!r}")
    if args.command == "emit" and not args.image:
        parser.error("emit requires --image, the digest reference of the image this runs in")

    if args.contract in ROW_TERM_OPS and not args.image:
        parser.error("row_terms_v1 requires the running image digest for emit and verify")
    packaged = _packaged()
    platforms, served = _lane_facts(packaged)
    image = args.image
    if image is None:
        platform_entry = packaged["activation_quantizers"]["platforms"][args.platform]
        if not isinstance(platform_entry, list) or not platform_entry:
            print(f"the packaged contract's {args.platform} entry is not a list of one "
                  "attestation per image; expected one attestation per image",
                  file=sys.stderr)
            return 2
        image = platform_entry[0]["generated"]["image"]
    block = _block(args.platform, image, args.contract)

    from tessera.serving.contract import require_runtime_image
    validate_attestation(block["platforms"][args.platform],
                         served.get(args.platform, set()),
                         require_image=require_runtime_image, schema=block["schema"], platform=args.platform,
                         at=(f"emitted {args.platform} attestation"
                             if args.command == "emit"
                             else f"fresh {args.platform} table"))

    if args.command == "emit":
        Path(args.out).write_text(json.dumps(block, indent=1) + "\n")
        print(f"wrote {args.out}")
        return 0
    published = packaged.get("activation_quantizers")
    if published is None:
        print("the packaged contract publishes no activation_quantizers block", file=sys.stderr)
        return 2
    entries = published["platforms"].get(args.platform, [])
    if not isinstance(entries, list):
        print(f"the packaged contract's {args.platform} entry is not a list of one "
              "attestation per image; expected one attestation per image",
              file=sys.stderr)
        return 2
    if args.image is not None:
        entries = [entry for entry in entries
                   if entry["generated"]["image"] == args.image]
        if not entries:
            print(f"the packaged contract attests no {args.platform} table generated on "
                  f"{args.image}", file=sys.stderr)
            return 2
    matched, differing = [], {}
    for entry in entries:
        old = entry.get("contracts", {}).get(args.contract)
        if old is None:
            continue
        fresh = block["platforms"][args.platform]["contracts"][args.contract]
        if old["vectors"] == fresh["vectors"]:
            matched.append(entry["generated"]["image"])
        else:
            differing[entry["generated"]["image"]] = [
                f["id"] for f, o in zip(fresh["vectors"], old["vectors"]) if f != o]
    if matched:
        print(f"{len(block['platforms'][args.platform]['contracts'][args.contract]['vectors'])} "
              f"vectors reproduce the packaged table generated on {matched[0]} "
              f"({block['platforms'][args.platform]['generated']['device']})")
        return 0
    if not differing:
        print(f"the packaged contract attests nothing for {args.platform}/{args.contract}",
              file=sys.stderr)
        return 2
    first, ids = next(iter(differing.items()))
    print(f"this runtime no longer emits the packaged table generated on {first}; "
          f"regenerate it. differing vectors: {ids or 'the vector set itself moved'}",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
