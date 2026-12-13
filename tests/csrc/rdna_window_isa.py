"""Compile each RDNA window family. Check kernel instructions and report static resources."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _rdna_hipcc_version import require_serve_hipcc
from _rdna_sum_routes_isa import sum_routes_failures
from rdna_route_isa import ROUTE_KERNELS, route_kernel_failures

# rdna_regdirect_common.cuh brings these kernels. Their own audits check them below.
SHARED_KERNELS = (*ROUTE_KERNELS, "sum_routes_kernel")


def audit(assembly, arch, family, lds_bytes):
    if f'amdgcn-amd-amdhsa--{arch}"' not in assembly:
        raise ValueError(f"missing {arch} target")
    records = re.findall(r"^  - \.args:.*?(?=^  - \.args:|^amdhsa\.|^\.\.\.)", assembly, re.M | re.S)
    found = set()
    for record in records:
        fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", record, re.M))
        name = fields["name"]
        if "probe" in name or any(marker in name for marker in SHARED_KERNELS):
            continue
        decoded = subprocess.check_output(["c++filt", name], text=True).strip()
        if "window_kernel<" in decoded:
            bits, strategy, mt, fold = re.search(r"window_kernel<(\d+), \([^)]*\)(\d+), (\d+), (true|false)>", decoded).groups()
            kind = ["single", "pair"][int(strategy)]
        elif "reduce_kernel<" in decoded:
            bits, kind, mt, fold = "0", "reduce", re.search(r"reduce_kernel<(\d+)>", decoded)[1], "false"
        elif "::sum_kernel(" in decoded:
            bits, kind, mt, fold = "0", "sum", "0", "false"
        else:
            raise ValueError(f"unexpected kernel {decoded}")
        folded = fold == "true"
        key = (int(bits), kind, int(mt), folded)
        body = assembly.split(f"\n{name}:", 1)[1].split(f"\n\t.size\t{name},", 1)[0]
        ops = set(re.findall(r"^\s+(v_wmma_\w+)\s", body, re.M))
        expected = set()
        if kind in ("single", "pair"):
            dtype = "bf16" if family == 0 else "f16" if folded or arch == "gfx1151" else "fp8_fp8"
            expected.add("v_wmma_f32_16x16x16_" + dtype)
        lds = int(fields["group_segment_fixed_size"])
        if expected:
            # Add the largest dynamic table allocation permitted for this compiled panel.
            sizes = [2 ** width * (2 if family == 0 else 1) for width in range(10, int(bits) + 1)]
            lds += max(size * (2 if kind == "pair" and lds + 2 * size <= lds_bytes else 1) for size in sizes)
            lds += (2 if kind == "pair" else 1) * int(mt) * 16 * 64 * 4
        spills = int(fields["vgpr_spill_count"]) + int(fields["sgpr_spill_count"])
        if (key in found or ops != expected or lds > lds_bytes or spills or
                fields["private_segment_fixed_size"] != "0" or fields["wavefront_size"] != "32"):
            raise ValueError(f"{decoded}: instructions={ops}, LDS={lds}, spills={spills}, private={fields['private_segment_fixed_size']}")
        found.add(key)
        print(arch, family, bits, kind, mt, fold, lds, fields["vgpr_count"], fields["sgpr_count"], spills,
              ",".join(sorted(ops)) or "-", sep="\t")
    required = {(0, "sum", 0, False), (0, "reduce", 1, False), (0, "reduce", 2, False)}
    for fold in ([False, True] if family == 2 else [False]):
        for kind, tiles in (("single", (1, 2, 4)), ("pair", (1, 2))):
            required.update((14, kind, mt, fold) for mt in tiles)
    if found != required:
        raise ValueError(f"missing or unexpected kernels: {found ^ required}")
    # The route plan runs on the device with the register-direct route kernels.
    if failures := route_kernel_failures(assembly) + sum_routes_failures(assembly, arch):
        raise ValueError("; ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=["gfx1151", "gfx1201"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", action="store_true", help="also run the standalone tests on the named device")
    args = parser.parse_args()
    require_serve_hipcc(args.arch)
    root = Path(__file__).resolve().parents[2]
    args.out.mkdir(exist_ok=True, parents=True)
    print("arch\tfamily\tL\tkernel\tMT\tfolded\tLDS_B\tVGPR\tSGPR\tspills\tWMMA")
    for family in range(3):
        flags = ["hipcc", f"--offload-arch={args.arch}", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
                 f"-DTESSERA_RDNA_FAMILY={family}", "-I", str(root / "src/tessera/serving/csrc"),
                 str(root / "tests/csrc/test_rdna_window.hip")]
        prefix = args.out / f"{args.arch}-{family}"
        asm = prefix.with_suffix(".s")
        subprocess.run([*flags, "--offload-device-only", "-S", "-o", str(asm)], check=True)
        reader = (root / "src/tessera/serving/csrc/rdna_window_reader.cuh").read_text()
        lds_bytes = int(re.search(r"constexpr int lds_bytes = (\d+);", reader)[1])
        audit(asm.read_text(), args.arch, family, lds_bytes)
        if args.run:
            subprocess.run([*flags, "-o", str(prefix)], check=True)
            subprocess.run([prefix.resolve()], check=True, stdout=sys.stderr)


if __name__ == "__main__":
    main()
