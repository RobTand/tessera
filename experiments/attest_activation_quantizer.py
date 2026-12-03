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
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root)]

from tessera.serving.activation_attestation import (  # noqa: E402
    ACTIVATION_QUANTIZER_SCHEMA, ACTIVATION_QUANTIZER_V3_SCHEMA,
    ROW_TERM_OPS,
    PROBES,
    validate_attestation,
)

from experiments.activation_row_terms import cuda_row_term_vectors  # noqa: E402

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

def row_term_vectors(name, width=64):
    return cuda_row_term_vectors(name, width)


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
