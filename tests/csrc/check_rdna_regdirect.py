"""Compile the standalone HIP test, check every kernel's ISA and resources, and optionally run it."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _rdna_gather_isa import gather_failures
from _rdna_hipcc_version import require_serve_hipcc
from _rdna_sum_routes_isa import sum_routes_failures


def num_vgpr(text, name):
    """VGPR count of kernel `name`; ROCm 7.2.4 emits the directive as `.set .L<name>.num_vgpr`."""
    match = re.search(rf"\.set (?:\.L)?{re.escape(name)}\.num_vgpr, (\d+)", text)
    if match is None:
        raise ValueError(f"{name}: missing .set ...num_vgpr directive")
    return int(match[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-isa", type=Path, help="write the assembly used for the checks")
    args = parser.parse_args()
    require_serve_hipcc(args.arch)
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "src"))
    from tessera import rdna_regdirect
    from rdna_route_isa import route_kernel_failures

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
                if not re.search(r"(?m)^    \.wavefront_size:\s+32$", record):
                    raise ValueError(f"{name[1]} must use wave32")
                spills[name[1]] = tuple(int(re.search(rf"(?m)^    \.{reg}_spill_count:\s+(\d+)", record)[1])
                                        for reg in ("sgpr", "vgpr"))
        gathers = {tuple(map(int, m)) for m in re.findall(r"18gather_rows_kernelILi(\d+)ELb([01])E", text)}
        if gathers != {(l, mx) for l in range(10, 15) for mx in (0, 1)}:
            raise ValueError(f"missing CHANNEL or MX gathers: {sorted(gathers)}")
        reducers = set()
        paired_reducers = set()
        probe = False
        for match in re.finditer(r"\.amdhsa_kernel (\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
            name, metadata = match.groups()
            private = int(re.search(r"\.amdhsa_private_segment_fixed_size (\d+)", metadata)[1])
            static = int(re.search(r"\.amdhsa_group_segment_fixed_size (\d+)", metadata)[1])
            if static:
                raise ValueError(f"{name} uses {static} static LDS bytes, expected 0")
            sgprs, vgprs = spills[name]
            if private or sgprs or vgprs:
                raise ValueError(f"{name} uses {private} private bytes and spills {sgprs} SGPRs and {vgprs} VGPRs")
            if name == "rdna_wmma_atom":
                probe = opcode in text[text.rindex(name + ":", 0, match.start()):match.start()]
            reducer = re.search(r"13reduce_splitsILi([12])ELi([14])ELb([01])E", name)
            if reducer or re.search(r"20reduce_splits_pairedILi", name):
                next_free = int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", metadata)[1])
                used = num_vgpr(text, name)
                if next_free != used:
                    raise ValueError(f"{name} has next_free_vgpr {next_free}, used {used}")
            if reducer:
                p, width, mx = map(int, reducer.groups())
                reducers.add((p, width, mx))
                body = text[text.rindex(name + ":", 0, match.start()):match.start()]
                if width == 4 and not (re.search(r"(?:global|flat)_load_(?:b128|dwordx4)\b", body)
                                       and re.search(r"(?:global|flat)_store_(?:b64|dwordx2)\b", body)):
                    raise ValueError(f"{name} lacks a four-column partial load or BF16 store")
            paired_reducer = re.search(r"20reduce_splits_pairedILi([12])ELi([14])ELb([01])E", name)
            if paired_reducer:
                p, width, mx = map(int, paired_reducer.groups())
                paired_reducers.add((p, width, mx))
                body = text[text.rindex(name + ":", 0, match.start()):match.start()]
                if width == 4 and not re.search(r"(?:global|flat)_store_(?:b64|dwordx2)\b", body):
                    raise ValueError(f"{name} lacks a four-column BF16 store")
        if failures := sum_routes_failures(text, args.arch) + gather_failures(text, args.arch, set(range(10, 15)), 16):
            raise ValueError("\n".join(failures))
        if not probe:
            raise ValueError(f"missing rdna_wmma_atom hardware probe with {opcode}")
        if failures := route_kernel_failures(text):
            raise ValueError("\n".join(failures))
        if reducers != {(p, width, mx) for p in (1, 2) for width in (1, 4) for mx in (0, 1)}:
            raise ValueError(f"missing split reduction widths: found {sorted(reducers)}")
        if paired_reducers != {(p, width, mx) for p in (1, 2) for width in (1, 4) for mx in (0, 1)}:
            raise ValueError(f"missing paired split reduction widths: found {sorted(paired_reducers)}")
        variants = set()
        prices = set()
        print("arch,mx,paired,L,projections,tables,M_tiles,dump,static_LDS_bytes,dynamic_LDS_bytes,VGPRs_used,next_free_VGPR,private_bytes,SGPR_spills,VGPR_spills", flush=True)
        for match in re.finditer(r"\.amdhsa_kernel (\w*regdirect(6kernel|13kernel_paired)"
                                 r"ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E(?:Lb([01])E)?Lb([01])E\w*)\n"
                                 r"(.*?)\.end_amdhsa_kernel", text, re.S):
            name, variant_name, window, projections, tables, mt, dump, mx, metadata = match.groups()
            paired = int(variant_name == "13kernel_paired")
            dump = dump or "0"
            lds, next_free, private = [int(re.search(rf"\.amdhsa_{field} (\d+)", metadata)[1])
                                   for field in ("group_segment_fixed_size", "next_free_vgpr", "private_segment_fixed_size")]
            vgprs = num_vgpr(text, name)
            body = text[text.rindex(name + ":", 0, match.start()):match.start()]
            streaming = re.search(r"(?:global|flat)_load_(?:b32|dword)\b[^\n]*(?:TH_LOAD_NT|\bslc\s+dlc\b)", body)
            if bool(streaming) != (args.arch == "gfx1201" and mt == "1" and dump == "0"):
                raise ValueError(f"{name} has the wrong R4 wire cache policy on {args.arch}")
            nbytes = rdna_regdirect.lds_bytes(int(window), int(tables), arch=args.arch, dump=dump == "1")
            prices.add(f"static_assert(lds_bytes({window}, {tables}, {int(args.arch == 'gfx1151')}, {dump}) == {nbytes});")
            if next_free != vgprs:
                raise ValueError(f"{name} has next_free_vgpr {next_free}, used {vgprs}")
            if dump == "0" and opcode not in body:
                raise ValueError(f"{name} lacks {opcode}")
            if args.arch == "gfx1151" and dump == "0" and not re.search(r"ds_(?:load|read)_u16(?:_d16(?:_hi)?)?\b", body):
                raise ValueError(f"{name} lacks a halfword LDS lookup")
            if not re.search(r"ds_(?:store|write)_b128\b|global_load_lds_b128\b", body):
                raise ValueError(f"{name} lacks a 16-byte LDS table copy")
            variant = (int(mx), paired, *map(int, (window, projections, tables, mt, dump)))
            variants.add(variant)
            print(args.arch, *variant, lds, nbytes, vgprs, next_free, private, *spills[name], sep=",", flush=True)
        expected = {(mx, pair, l, p, nt, mt, d) for l in range(10, 15) for p in (1, 2)
                    for nt in range(1, p + 1) for pair, d in ((0, 0), (0, 1), (1, 0))
                    for mx in ((0,) if d else (0, 1)) for mt in ((1,) if d else (1, 2, 4) if p == 1 else (1, 2))}
        if variants != expected:
            raise ValueError(f"missing or unexpected RDNA kernel variants: {expected ^ variants}")
        source = ['#include "rdna_regdirect.cuh"', "using tessera::rdna::regdirect::lds_bytes;", *sorted(prices)]
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-fsyntax-only",
                        "-I" + str(here.parents[1] / "src/tessera/serving/csrc"), "-"],
                       input="\n".join(source), text=True, check=True)
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect"
            subprocess.run([*common, "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
