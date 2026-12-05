"""Audit the Wave32 kernels and optionally run them on the matching device."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _rdna_gather_isa import gather_failures
from _rdna_sum_routes_isa import sum_routes_failures
from rdna_route_isa import route_kernel_failures


def audit(text, target):
    if f'amdgcn-amd-amdhsa--{target}"' not in text:
        raise ValueError(f"missing {target} code object")
    records = re.findall(r"^  - \.args:.*?(?=^  - \.args:|^amdhsa\.|^\.\.\.)", text, re.M | re.S)
    variants, reducers, errors = set(), set(), []
    opcode = "v_wmma_f32_16x16x16_bf16"
    print("target,kernel,static_LDS,private_bytes,SGPR_spills,VGPR_spills,VGPRs,wave_size,WMMA")
    for record in records:
        fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", record, re.M))
        name = fields["name"]
        resources = [int(fields[f]) for f in ("group_segment_fixed_size", "private_segment_fixed_size",
                                              "sgpr_spill_count", "vgpr_spill_count")]
        if resources != [0]*4 or fields["wavefront_size"] != "32":
            errors.append(f"{name}: LDS,private,SGPR spills,VGPR spills={resources}, wave={fields['wavefront_size']}")
        match = re.search(r"regdirect_bf166kernelILi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])ELb([01])ELb([01])", name)
        reducer = re.search(r"reduce_splitsILi(\d+)ELi(\d+)", name)
        if reducer:
            reducers.add(tuple(map(int, reducer.groups())))
        body = text.split("\n" + name + ":", 1)[1].split("\n\t.size\t" + name + ",", 1)[0]
        instructions = set(re.findall(r"^\s+(v_wmma_\w+)\s", body, re.M))
        compute = False
        if match:
            variant = tuple(map(int, match.groups()))
            variants.add(variant)
            compute = variant[3] == 0
        nt_widths = re.findall(r"^\s*(?:global|flat)_load_(\w+)\b[^\n]*\b(?:TH_LOAD_NT\w*|nt|slc)\b", body, re.M)
        stream_words = target == "gfx1201" and compute and variant[2] == 1
        if bool(nt_widths) != stream_words or set(nt_widths) - {"b32", "dword"}:
            errors.append(f"{name}: wrong non-temporal word-load policy on {target}")
        if instructions != ({opcode} if compute else set()):
            errors.append(f"{name}: unexpected WMMA instructions {instructions}")
        print(target, name, *resources, fields["vgpr_count"], fields["wavefront_size"],
              opcode if compute else "-", sep=",")
    # (P, NT, MT, dump, routed, column-permuted slots, rates 9..14): the wide reader is dense P=1 only.
    expected = {(p, nt, mt, dump, routed, colperm, wide) for p in (1, 2) for nt in range(1, p+1) for dump in (0, 1)
                for mt in ((1,) if dump else (1, 2, 4) if p == 1 else (1, 2))
                for routed in ((0,) if dump else (0, 1)) for colperm in (0, 1)
                for wide in ((0, 1) if p == 1 and not routed else (0,))}
    if reducers != {(p, v) for p in (1, 2) for v in (1, 4)}:
        errors.append(f"unexpected Split-K reducers: {reducers}")
    if variants != expected:
        errors.append(f"missing or unexpected variants: {variants ^ expected}")
    errors += sum_routes_failures(text, target)
    errors += route_kernel_failures(text)
    errors += gather_failures(text, target, {None}, 16)
    if errors:
        raise ValueError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    flags = ["hipcc", "--offload-arch=" + args.target, "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
             "-I" + str(here.parents[1] / "src/tessera/serving/csrc"), str(here / "test_rdna_regdirect_bf16.hip")]
    with TemporaryDirectory() as tmp:
        asm = Path(tmp) / "kernel.s"
        subprocess.run([*flags, "--offload-device-only", "-S", "-o", asm], check=True)
        audit(asm.read_text(), args.target)
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect_bf16"
            subprocess.run([*flags, "-o", binary], check=True)
            result = subprocess.run([binary, args.target], stdout=subprocess.PIPE, text=True)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            if args.target == "gfx1201" and not re.search(
                r"^PASS exact_comparisons=([1-9]\d*) banded_comparisons=0 total_comparisons=\1\s*\Z", result.stdout, re.M
            ):
                raise ValueError("gfx1201 requires banded_comparisons=0 in the live PASS summary")


if __name__ == "__main__":
    main()
