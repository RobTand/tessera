"""Compile the standalone HIP test, check every kernel's ISA and resources, and optionally run it."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    common = ["hipcc", f"--offload-arch={args.target}", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
              "-I" + str(here.parents[1] / "src/tessera/serving/csrc"), str(here / "test_rdna_regdirect_a4.hip")]
    with TemporaryDirectory() as tmp:
        asm = Path(tmp) / "kernel.s"
        with (Path(tmp) / "headers").open("w+") as includes:
            result = subprocess.run([*common, "--offload-device-only", "-H", "-S", "-o", asm], stderr=includes)
            includes.seek(0)
            headers = includes.read()
            if result.returncode:
                raise RuntimeError(headers)
            if "hip/hip_runtime.h" not in headers or "hipblaslt" in headers.lower():
                raise ValueError("expected HIP runtime headers without hipBLASLt")
        text = asm.read_text()
        opcode = "v_wmma_f32_16x16x16_f16"
        registers = {}
        for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
            name = re.search(r"(?m)^    \.name:\s+(\S+)", record)
            if name:
                registers[name[1]] = tuple(int(re.search(rf"(?m)^    \.{field}:\s+(\d+)", record)[1])
                                           for field in ("vgpr_count", "sgpr_spill_count", "vgpr_spill_count"))
        failures = []
        reducers = set()
        for name, metadata in re.findall(r"\.amdhsa_kernel (\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
            private = int(re.search(r"\.amdhsa_private_segment_fixed_size (\d+)", metadata)[1])
            lds = int(re.search(r"\.amdhsa_group_segment_fixed_size (\d+)", metadata)[1])
            regs, sgprs, vgprs = registers[name]
            if private or sgprs or vgprs or lds:
                failures.append(f"{name}: private={private}, SGPR_spills={sgprs}, VGPR_spills={vgprs}, LDS={lds}")
            reducer = re.search(r"reduce_splitsILi(\d+)ELi(\d+)E", name)
            if reducer:
                p, width = map(int, reducer.groups())
                reducers.add((p, width))
                print(f"reducer {args.target} P={p} V={width} VGPRs={regs} LDS={lds} private={private} "
                      f"SGPR_spills={sgprs} VGPR_spills={vgprs}", flush=True)
        if reducers != {(p, width) for p in (1, 2) for width in (1, 4)}:
            failures.append(f"unexpected reducers {reducers}")
        variants = set()
        print("arch,L,projections,tables,M_tiles,dump,static_LDS_bytes,VGPRs_used,next_free_VGPR,private_bytes,SGPR_spills,VGPR_spills", flush=True)
        for match in re.finditer(r"\.amdhsa_kernel (\w*2a46kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])\w*)\n"
                                 r"(.*?)\.end_amdhsa_kernel", text, re.S):
            name, window, projections, tables, mt, dump, metadata = match.groups()
            lds, next_free, private = [int(re.search(rf"\.amdhsa_{field} (\d+)", metadata)[1])
                                   for field in ("group_segment_fixed_size", "next_free_vgpr", "private_segment_fixed_size")]
            vgprs, sgpr_spills, vgpr_spills = registers[name]
            body = text[text.rindex(name + ":", 0, match.start()):match.start()]
            reads_lds = re.search(r"\bds_(?:read|load)\w*\b", body)
            if lds or not reads_lds or (dump == "0" and opcode not in body):
                raise ValueError(f"{name} has incorrect LDS or WMMA instructions")
            variant = tuple(map(int, (window, projections, tables, mt, dump)))
            nt = re.findall(r"^\s*(?:global|flat)_load_(\w+)\b[^\n]*\b(?:TH_LOAD_NT\w*|nt|slc)\b", body, re.M)
            stream = args.target == "gfx1201" and mt == "1" and dump == "0"
            if bool(nt) != stream or len(nt) > int(projections) or set(nt) - {"b128", "dwordx4"}:
                failures.append(f"{variant}: unexpected non-temporal loads {nt}")
            caps = (105, 140, 156) if args.target == "gfx1151" else (95, 128, 156)
            limit = caps[(1, 2, 4).index(int(mt))]
            if vgprs > limit:
                failures.append(f"{variant} {args.target}: {vgprs} VGPRs exceed {limit}")
            variants.add(variant)
            print(args.target, *variant, lds, vgprs, next_free, private, sgpr_spills, vgpr_spills, sep=",", flush=True)
        expected = {(l, p, nt, mt, d) for l in range(10, 15) for p in (1, 2)
                    for nt in range(1, p + 1) for d in (0, 1)
                    for mt in ((1,) if d else (1, 2, 4) if p == 1 else (1, 2))}
        if variants != expected:
            raise ValueError(f"missing or unexpected RDNA kernel variants: {expected ^ variants}")
        if failures:
            raise ValueError("\n".join(failures))
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect_a4"
            subprocess.run([*common, "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
