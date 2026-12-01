"""Compile the standalone HIP test, check every kernel's ISA and resources, and optionally run it."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-isa", type=Path, help="write the assembly used for the checks")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "src"))
    from tessera import rdna_regdirect

    common = ["hipcc", f"--offload-arch={args.arch}", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
              "-I" + str(here.parents[1] / "src/tessera/serving/csrc"), str(here / "test_rdna_regdirect.hip")]
    with TemporaryDirectory() as tmp:
        asm = Path(tmp) / "kernel.s"
        subprocess.run([*common, "--offload-device-only", "-S", "-Wno-unused-command-line-argument", "-o", asm], check=True)
        text = asm.read_text()
        if args.save_isa:
            args.save_isa.write_text(text)
        opcode = "v_wmma_f32_16x16x16_" + ("f16" if args.arch == "gfx1151" else "fp8_fp8")
        spills = {}
        for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
            name = re.search(r"(?m)^    \.name:\s+(\S+)", record)
            if name:
                spills[name[1]] = tuple(int(re.search(rf"(?m)^    \.{reg}_spill_count:\s+(\d+)", record)[1])
                                        for reg in ("sgpr", "vgpr"))
        reducers = set()
        for match in re.finditer(r"\.amdhsa_kernel (\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
            name, metadata = match.groups()
            private = int(re.search(r"\.amdhsa_private_segment_fixed_size (\d+)", metadata)[1])
            sgprs, vgprs = spills[name]
            if private or sgprs or vgprs:
                raise ValueError(f"{name} uses {private} private bytes and spills {sgprs} SGPRs and {vgprs} VGPRs")
            reducer = re.search(r"reduce_splitsILi([12])ELi([14])E", name)
            if reducer:
                p, width = map(int, reducer.groups())
                reducers.add((p, width))
                body = text[text.rindex(name + ":", 0, match.start()):match.start()]
                if width == 4 and not (re.search(r"(?:global|flat)_load_(?:b128|dwordx4)\b", body)
                                       and re.search(r"(?:global|flat)_store_(?:b64|dwordx2)\b", body)):
                    raise ValueError(f"{name} lacks a four-column partial load or BF16 store")
        if reducers != {(p, width) for p in (1, 2) for width in (1, 4)}:
            raise ValueError(f"missing split reduction widths: found {sorted(reducers)}")
        variants = set()
        print("arch,L,projections,tables,M_tiles,dump,LDS_bytes,VGPRs_used,next_free_VGPR,private_bytes,SGPR_spills,VGPR_spills", flush=True)
        for match in re.finditer(r"\.amdhsa_kernel (\w*regdirect6kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])\w*)\n"
                                 r"(.*?)\.end_amdhsa_kernel", text, re.S):
            name, window, projections, tables, mt, dump, metadata = match.groups()
            lds, next_free, private = [int(re.search(rf"\.amdhsa_{field} (\d+)", metadata)[1])
                                   for field in ("group_segment_fixed_size", "next_free_vgpr", "private_segment_fixed_size")]
            vgprs = int(re.search(rf"\.set {re.escape(name)}\.num_vgpr, (\d+)", text)[1])
            body = text[text.rindex(name + ":", 0, match.start()):match.start()]
            if mt == "1" and dump == "0":
                streaming = re.search(r"(?:global|flat)_load_(?:b32|dword)\b[^\n]*(?:TH_LOAD_NT|\bslc\s+dlc\b)", body)
                if bool(streaming) != (args.arch == "gfx1201"):
                    raise ValueError(f"{name} has the wrong R4 wire cache policy on {args.arch}")
            nbytes = rdna_regdirect.lds_bytes(int(window), int(tables), arch=args.arch, dump=dump == "1")
            if lds != nbytes:
                raise ValueError(f"{name} uses {lds} LDS bytes, expected {nbytes}")
            if dump == "0" and opcode not in body:
                raise ValueError(f"{name} lacks {opcode}")
            if args.arch == "gfx1151" and dump == "0" and not re.search(r"ds_(?:load|read)_u16(?:_d16(?:_hi)?)?\b", body):
                raise ValueError(f"{name} lacks a halfword LDS lookup")
            if not re.search(r"ds_(?:store|write)_b128\b|global_load_lds_b128\b", body):
                raise ValueError(f"{name} lacks a 16-byte LDS table copy")
            variant = tuple(map(int, (window, projections, tables, mt, dump)))
            variants.add(variant)
            print(args.arch, *variant, lds, vgprs, next_free, private, *spills[name], sep=",", flush=True)
        expected = {(l, p, nt, mt, d) for l in range(10, 15) for p in (1, 2)
                    for nt in range(1, p + 1) for d in (0, 1)
                    for mt in ((1,) if d else (1, 2, 4) if p == 1 else (1, 2))}
        if variants != expected:
            raise ValueError(f"missing or unexpected RDNA kernel variants: {expected ^ variants}")
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect"
            subprocess.run([*common, "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
