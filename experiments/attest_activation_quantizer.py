"""Generate ``runtime_contract.json``'s ``activation_quantizers`` block (#484).

The static NVFP4 probes measure vLLM's group quantizer. Each row-term vector
records two native terms in logical byte order. It identifies the CUDA or ROCm
operator and the SHA-256 of its loaded shared library.

For an image-backed measurement, run the command in the specified image.

    python3 experiments/attest_activation_quantizer.py emit \\
        --platform sm_121 --image <image digest> \\
        --out activation_quantizers.json
    python3 experiments/attest_activation_quantizer.py verify \\
        --platform sm_121 --image <image digest>

For a bare-metal ROCm measurement, omit ``--image`` and specify
``--contract e4m3_per_row_unfloored_t2``.
Use ``verify --verdict-json PATH`` to record the result for automation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform as host_platform
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path

os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root)]

from tessera.serving.activation_attestation import (  # noqa: E402
    ACTIVATION_QUANTIZER_SCHEMA, ACTIVATION_QUANTIZER_V3_SCHEMA,
    ROW_TERM_CONTRACTS, ROW_TERM_OPS_BY_BACKEND,
    PROBES,
    platform_allows_bare_metal,
    validate_attestation,
)

from experiments.activation_row_terms import cuda_row_term_vectors, measure_row_terms  # noqa: E402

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
    import torch
    from tessera.serving.backend import backend

    if backend(torch) != "hip":
        return cuda_row_term_vectors(name, width)

    op = ROW_TERM_OPS_BY_BACKEND["rocm"].get(name)
    if op is None:
        raise ValueError(f"no rocm row_terms_v1 operator for {name}")
    from tessera import rdna_quant

    probe = torch.empty(1, dtype=torch.bfloat16, device="cuda")
    lib = rdna_quant._extension(probe)
    return measure_row_terms(name, width, "rocm", op, lib, rdna_quant.e4m3_per_row_unfloored_t2_packed)


def _rocm_driver():
    try:
        version = Path("/sys/module/amdgpu/version").read_text().strip()
    except OSError:
        version = ""
    if version:
        return version
    try:
        output = subprocess.check_output(["rocm-smi", "--showdriverversion"], text=True)
    except (OSError, subprocess.CalledProcessError):
        output = ""
    for line in output.splitlines():
        label, _, version = line.partition(":")
        if label.strip().lower() == "driver version" and version.strip():
            return version.strip()
    release = host_platform.release().strip()
    if not release:
        raise ValueError("ROCm driver version and kernel release are empty")
    return release


def _generated(image, platform):
    import torch

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    rocm = platform.startswith("gfx")
    if rocm:
        device_id = {"gcn_arch": platform}
        driver = _rocm_driver()
    else:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).splitlines()[0].strip()
        device_id = {"compute_capability": f"{props.major}.{props.minor}"}
    with (Path(__file__).resolve().parents[1] / GENERATOR).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "image": image,
        "vllm": None if rocm and image is None else importlib.metadata.version("vllm"),
        "torch": torch.__version__,
        "device": props.name,
        **device_id,
        "driver": driver,
        "generator_sha256": digest,
    }


def _block(platform, image, contract_name):
    import torch
    from tessera.serving.backend import probed_platform_token

    measured = probed_platform_token(torch.cuda.current_device(), torch)
    if platform != measured:
        raise ValueError(f"requested platform {platform!r}, measured {measured!r}")
    if contract_name in ROW_TERM_CONTRACTS:
        schema = ACTIVATION_QUANTIZER_V3_SCHEMA
        contract = {"vectors": row_term_vectors(contract_name)}
    else:
        from static_nvfp4_attestation import _run_probes
        schema = ACTIVATION_QUANTIZER_SCHEMA
        contract = {**OPERATORS[contract_name], "vectors": _run_probes(PROBES)}
    return {"schema": schema, "generator": GENERATOR,
            "platforms": {platform: {"generated": _generated(image, platform),
                                     "contracts": {contract_name: contract}}}}


def _packaged():
    """Read the lane table before the first receipt for a platform exists."""
    from tessera.serving.contract import contract_path
    return json.loads(contract_path().read_text())


def _served_contracts(lane):
    served = {}
    for cell in lane["cells"]:
        served.setdefault(cell["platform"], set()).add(cell["activation_contract"])
    return served


def _scope(args, parser):
    if args.contract not in OPERATORS and args.contract not in ROW_TERM_CONTRACTS:
        parser.error(f"no operator is bound to activation contract {args.contract!r}")
    packaged = _packaged()
    lane = packaged["lane_eligibility"]
    bare_metal = platform_allows_bare_metal(args.platform, lane["platforms"])
    if args.image == "" or (args.image is None and not (bare_metal and args.contract in ROW_TERM_CONTRACTS)):
        parser.error(f"{args.command} requires --image, the digest reference of the running image")
    return packaged, bare_metal


def _checked_block(args, packaged, bare_metal):
    from tessera.serving.contract import require_runtime_image

    block = _block(args.platform, args.image, args.contract)
    validate_attestation(block["platforms"][args.platform],
                         _served_contracts(packaged["lane_eligibility"]).get(args.platform, set()),
                         require_image=require_runtime_image, schema=block["schema"], platform=args.platform,
                         allow_bare_metal=bare_metal,
                         at=(f"emitted {args.platform} attestation"
                             if args.command == "emit"
                             else f"fresh {args.platform} table"))
    return block


def _verify(args, packaged, bare_metal, verdict):
    published = packaged.get("activation_quantizers")
    if published is None:
        raise ValueError("the packaged contract publishes no activation_quantizers block")
    entries = published["platforms"].get(args.platform, [])
    if not isinstance(entries, list):
        raise ValueError(f"the packaged contract's {args.platform} entry must be a list of attestations")
    scope = args.image if args.image is not None else "bare-metal ROCm"
    entries = [entry for entry in entries if entry["generated"]["image"] == args.image]
    if not entries:
        raise ValueError(f"the packaged contract attests no {args.platform} table for {scope}")
    try:
        fresh_entry = _checked_block(args, packaged, bare_metal)["platforms"][args.platform]
    except SystemExit as error:
        raise ValueError(str(error)) from error
    fresh = fresh_entry["contracts"][args.contract]["vectors"]
    verdict["vectors"] = len(fresh)
    for entry in entries:
        old = entry.get("contracts", {}).get(args.contract)
        if old is None:
            continue
        if old["vectors"] == fresh:
            verdict["matched"].append(scope)
        else:
            verdict["differing"][scope] = [
                (f if f is not None else o)["id"]
                for f, o in zip_longest(fresh, old["vectors"]) if f != o]
    if verdict["matched"]:
        print(f"{len(fresh)} vectors reproduce the packaged table for {scope} "
              f"({fresh_entry['generated']['device']})")
        return 0
    if not verdict["differing"]:
        raise ValueError(f"the packaged contract attests nothing for {args.platform}/{args.contract}")
    print(f"this runtime differs from the packaged table for {scope}. "
          f"Differing vectors {verdict['differing'][scope]}", file=sys.stderr)
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("emit", "verify"):
        one = sub.add_parser(name)
        one.add_argument("--platform", required=True)
        one.add_argument("--contract", default="e2m1_group16_ue4m3_static")
        one.add_argument("--image",
                         help="the running image digest. Omit only for bare-metal ROCm row terms.")
        if name == "emit":
            one.add_argument("--out", required=True)
        else:
            one.add_argument("--verdict-json", type=Path, help="write the verification result to this file")
    args = parser.parse_args(argv)
    if args.command == "emit":
        block = _checked_block(args, *_scope(args, parser))
        Path(args.out).write_text(json.dumps(block, indent=1) + "\n")
        print(f"wrote {args.out}")
        return 0
    verdict = {"status": "error", "exit_code": 2, "platform": args.platform,
               "contract": args.contract, "image": args.image, "vectors": 0,
               "matched": [], "differing": {}}
    try:
        packaged, bare_metal = _scope(args, parser)
        code = _verify(args, packaged, bare_metal, verdict)
        verdict.update(exit_code=code, status="pass" if code == 0 else "fail")
    except Exception as error:
        print(f"verify: {error}", file=sys.stderr)
    finally:
        if args.verdict_json is not None:
            args.verdict_json.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return verdict["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
