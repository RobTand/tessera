"""Compile the standalone HIP test, check every kernel's ISA and resources, and optionally run it."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    common = ["hipcc", f"--offload-arch={args.arch}", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
              "-I" + str(here.parents[1] / "src/tessera/serving/csrc"), str(here / "test_rdna_regdirect.hip")]
    with TemporaryDirectory() as tmp:
        asm = Path(tmp) / "kernel.s"
        subprocess.run([*common, "--offload-device-only", "-S", "-Wno-unused-command-line-argument", "-o", asm], check=True)
        text = asm.read_text()
        opcode = "v_wmma_f32_16x16x16_" + ("f16" if args.arch == "gfx1151" else "fp8_fp8")
        variants = set()
        print("arch,L,projections,tables,dump,LDS_bytes,VGPRs_used,next_free_VGPR,private_bytes", flush=True)
        for match in re.finditer(r"\.amdhsa_kernel (\w*regdirect6kernelILi(\d+)ELi(\d+)ELi(\d+)ELb([01])\w*)\n"
                                 r"(.*?)\.end_amdhsa_kernel", text, re.S):
            name, window, projections, tables, dump, metadata = match.groups()
            lds, next_free, private = [int(re.search(rf"\.amdhsa_{field} (\d+)", metadata)[1])
                                   for field in ("group_segment_fixed_size", "next_free_vgpr", "private_segment_fixed_size")]
            vgprs = int(re.search(rf"\.set {re.escape(name)}\.num_vgpr, (\d+)", text)[1])
            body = text[text.rindex(name + ":", 0, match.start()):match.start()]
            if private:
                raise ValueError(f"{name} uses {private} private bytes per work item")
            if lds != 256 + (int(tables) << int(window)) or (dump == "0" and opcode not in body):
                raise ValueError(f"{name} has incorrect LDS or WMMA instruction")
            variant = tuple(map(int, (window, projections, tables, dump)))
            variants.add(variant)
            print(args.arch, *variant, lds, vgprs, next_free, private, sep=",", flush=True)
        expected = {(l, p, nt, d) for l in range(10, 15) for p in (1, 2) for nt in range(1, p + 1) for d in (0, 1)}
        if variants != expected:
            raise ValueError(f"missing or unexpected RDNA kernel variants: {expected ^ variants}")
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect"
            subprocess.run([*common, "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
