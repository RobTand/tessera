"""Compile the standalone HIP test, check every kernel's ISA and resources, and optionally run it."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def isa(text, name, end):
    body = text[text.rindex(name + ":", 0, end):end]
    body = re.sub(r"\.LBB\d+_", ".LBB_", body)
    return [line.partition(";")[0].split("//")[0].strip() for line in body.splitlines()
            if re.match(r"^(?:\s+[a-z]\w*(?:\s|$)|\.LBB_\d+:)", line)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Compare BF16 and dump producer ISA with this checkout")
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
        baseline = {}
        if args.baseline:
            base = args.baseline.resolve()
            subprocess.run([*common[:-2], "-I" + str(base / "src/tessera/serving/csrc"),
                            str(base / "tests/csrc/test_rdna_regdirect_a4.hip"),
                            "--offload-device-only", "-S", "-o", asm], check=True)
            before = asm.read_text()
            for m in re.finditer(r"\.amdhsa_kernel (\w*2a46kernelILi\d+ELi[12]E\w+)\n(.*?)\.end_amdhsa_kernel", before, re.S):
                baseline[m[1]] = (isa(before, m[1], m.start()), int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", m[2])[1]))
        opcode = "v_wmma_f32_16x16x16_f16"
        registers = {}
        for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
            name = re.search(r"(?m)^    \.name:\s+(\S+)", record)
            if name:
                registers[name[1]] = tuple(int(re.search(rf"(?m)^    \.{field}:\s+(\d+)", record)[1])
                                           for field in ("vgpr_count", "sgpr_spill_count", "vgpr_spill_count", "wavefront_size", "sgpr_count"))
        failures = []
        reducers = set()
        for name, metadata in re.findall(r"\.amdhsa_kernel (\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
            private = int(re.search(r"\.amdhsa_private_segment_fixed_size (\d+)", metadata)[1])
            lds = int(re.search(r"\.amdhsa_group_segment_fixed_size (\d+)", metadata)[1])
            regs, sgprs, vgprs, wave, scalar_regs = registers[name]
            if wave != 32:
                failures.append(f"{name}: wavefront_size={wave}, expected 32")
            if private or sgprs or vgprs or lds:
                failures.append(f"{name}: private={private}, SGPR_spills={sgprs}, VGPR_spills={vgprs}, LDS={lds}")
            reducer = re.search(r"reduce_splitsILi(\d+)ELi(\d+)E", name)
            if reducer:
                p, width = map(int, reducer.groups())
                reducers.add(("bf16", p, width))
                print(f"reducer {args.target} P={p} V={width} VGPRs={regs} SGPRs={scalar_regs} LDS={lds} private={private} "
                      f"SGPR_spills={sgprs} VGPR_spills={vgprs}", flush=True)
            fused = re.search(r"reduce_splits_(quant|token_sum)ILi(\d+)E", name)
            if fused:
                mode, width = fused.groups()
                reducers.add((mode, 2 if mode == "quant" else 1, int(width)))
                print(f"{mode} reducer {args.target} V={width} VGPRs={regs} SGPRs={scalar_regs} LDS={lds}", flush=True)
        if reducers != {(mode, p, v) for mode, p in (("bf16", 1), ("bf16", 2), ("quant", 2), ("token_sum", 1))
                        for v in (1, 4)}:
            failures.append(f"unexpected reducers {reducers}")
        variants, fused_tiles = set(), set()
        print("arch,L,projections,tables,M_tiles,dump,static_LDS_bytes,VGPRs_used,next_free_VGPR,private_bytes,SGPR_spills,VGPR_spills,SGPRs_used,output", flush=True)
        for match in re.finditer(r"\.amdhsa_kernel (\w*2a46kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])\w*)\n"
                                 r"(.*?)\.end_amdhsa_kernel", text, re.S):
            name, window, op, tables, mt, dump, metadata = match.groups()
            projections, output = {"1": (1, "bf16"), "2": (2, "bf16"),
                                   "3": (2, "quant"), "4": (1, "partials")}[op]
            fused, dump = output != "bf16", int(dump)
            lds, next_free, private = [int(re.search(rf"\.amdhsa_{field} (\d+)", metadata)[1])
                                   for field in ("group_segment_fixed_size", "next_free_vgpr", "private_segment_fixed_size")]
            vgprs, sgpr_spills, vgpr_spills, _, sgprs = registers[name]
            body = text[text.rindex(name + ":", 0, match.start()):match.start()]
            reads_lds = re.search(r"\bds_(?:read|load)\w*\b", body)
            if lds or not reads_lds or (not dump and opcode not in body):
                raise ValueError(f"{name} has incorrect LDS or WMMA instructions")
            variant = tuple(map(int, (window, projections, tables, mt, dump)))
            nt = re.findall(r"^\s*(?:global|flat)_load_(\w+)\b[^\n]*\b(?:TH_LOAD_NT\w*|nt|slc)\b", body, re.M)
            stream = args.target == "gfx1201" and mt == "1" and not dump
            if bool(nt) != stream or len(nt) > int(projections) or set(nt) - {"b128", "dwordx4"}:
                failures.append(f"{variant}: unexpected non-temporal loads {nt}")
            (fused_tiles if fused else variants).add(variant)
            if args.baseline and not fused and baseline.pop(name, None) != (isa(text, name, match.start()), next_free):
                failures.append(f"{variant}: BF16/dump producer ISA or VGPR allocation changed")
            print(args.target, *variant, lds, vgprs, next_free, private, sgpr_spills, vgpr_spills, sgprs,
                  "dump" if dump else output, sep=",", flush=True)
        expected = {(l, p, nt, mt, d) for l in range(10, 15) for p in (1, 2)
                    for nt in range(1, p + 1) for d in (0, 1)
                    for mt in ((1,) if d else (1, 2, 4) if p == 1 else (1, 2))}
        if variants != expected:
            raise ValueError(f"missing or unexpected RDNA kernel variants: {expected ^ variants}")
        if baseline:
            failures.append(f"missing baseline kernels {sorted(baseline)}")
        expected_fused = {v for v in expected if not v[-1]}
        if fused_tiles != expected_fused:
            failures.append(f"missing or unexpected fused producers {expected_fused ^ fused_tiles}")
        if failures:
            raise ValueError("\n".join(failures))
        if args.baseline:
            print(f"PASS {args.target}: {len(variants)} identical BF16/dump producer instruction streams and VGPR allocations")
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect_a4"
            subprocess.run([*common, "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
