"""Compile the standalone HIP test, check every kernel's ISA and resources, and optionally run it."""
import argparse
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
from rdna_route_isa import route_kernel_failures


INT_DIV = re.compile(r"\b(?:[vs]_cvt_(?:u32_f(?:32|64)|f(?:32|64)_u32)|v_rcp_f64|"
                     r"[sv]_div_[ui]\d+|__u?(?:div|mod)(?:si|di)3)\w*\b")


def isa(text, name, end):
    body = text[text.rindex(name + ":", 0, end):end]
    body = re.sub(r"\.LBB\d+_", ".LBB_", body)
    return [line.partition(";")[0].split("//")[0].strip() for line in body.splitlines()
            if re.match(r"^(?:\s+[a-z]\w*(?:\s|$)|\.LBB_\d+:)", line)]


def k_loop(ops):
    """The shortest backward-branch range that holds a WMMA and encloses no inner WMMA loop."""
    labels = {op[:-1]: i for i, op in enumerate(ops) if op.endswith(":")}
    loops = [(labels[op.split()[-1]], i) for i, op in enumerate(ops)
             if op.startswith(("s_branch", "s_cbranch")) and labels.get(op.split()[-1], i) < i]
    wmma_loops = [(start, end) for start, end in loops if any(op.startswith("v_wmma") for op in ops[start:end])]
    headers = {start for start, _ in wmma_loops}
    inner = [ops[start:end] for start, end in wmma_loops if not any(start < h < end for h in headers)]
    return min(inner, key=len, default=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=("gfx1151", "gfx1201"))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Compare BF16 and dump producer ISA with this checkout")
    args = parser.parse_args()
    require_serve_hipcc(args.target)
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
                if re.search(r"Lb[01]ELb1EE", m[1]):
                    continue  # W4A16 has no W4A4 baseline.
                baseline[m[1]] = (isa(before, m[1], m.start()), int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", m[2])[1]))
        fp16, bf16 = ("v_wmma_f32_16x16x16_" + t for t in ("f16", "bf16"))
        registers = {}
        for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
            name = re.search(r"(?m)^    \.name:\s+(\S+)", record)
            if name:
                registers[name[1]] = tuple(int(re.search(rf"(?m)^    \.{field}:\s+(\d+)", record)[1])
                                           for field in ("vgpr_count", "sgpr_spill_count", "vgpr_spill_count", "wavefront_size", "sgpr_count"))
        # The compiler's own waves per SIMD for each kernel, from the comment block that follows its descriptor.
        occupancy = {}
        for block in text.split(".amdhsa_kernel ")[1:]:
            name, waves = block.split(None, 1)[0], re.search(r"(?m)^; Occupancy: (\d+)$", block)
            if not waves:
                raise ValueError(f"{name}: the compiler reported no occupancy")
            occupancy[name] = int(waves[1])
        failures = []
        producers = {}
        reducers = set()
        print("arch,L,projections,tables,M_tiles,dump,static_LDS_bytes,VGPRs_used,next_free_VGPR,private_bytes,SGPR_spills,VGPR_spills,SGPRs_used,waves_per_SIMD,output,kernel", flush=True)
        for match in re.finditer(r"\.amdhsa_kernel (\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
            name, metadata = match.groups()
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
            if "17route_pack_kernel" in name:
                body = text[text.rindex(name + ":", 0, match.start()):match.start()]
                if INT_DIV.findall(body) or not re.search(r"\bds_bpermute_b32\b", body):
                    failures.append(f"{name}: integer division or no cross-lane scan")
            producer = re.search(r"2a4(6kernel|12dense_kernel)ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E(?:Lb([01])E)?Lb([01])EE", name)
            if not producer:
                continue
            kind, window, op, tables, mt, dump, act = producer.groups()
            w4a16 = act == "1"
            dense = kind == "12dense_kernel"
            dump = int(dump or 0)
            projections, output = {"1": (1, "bf16"), "2": (2, "bf16"),
                                   "3": (2, "quant"), "4": (1, "partials")}[op]
            if w4a16:
                output = "w4a16" if output == "bf16" else "w4a16_" + output
            opcode, wrong = (bf16, fp16) if w4a16 else (fp16, bf16)
            next_free = int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", metadata)[1])
            body = text[text.rindex(name + ":", 0, match.start()):match.start()]
            reads_lds = re.search(r"\bds_(?:read|load)\w*\b", body)
            if lds or not reads_lds or wrong in body or (not dump and opcode not in body):
                raise ValueError(f"{name} has incorrect LDS or WMMA instructions")
            variant = tuple(map(int, (window, projections, tables, mt, dump)))
            nt = re.findall(r"^\s*(?:global|flat)_load_(\w+)\b[^\n]*\b(?:TH_LOAD_NT\w*|nt|slc)\b", body, re.M)
            stream = args.target == "gfx1201" and mt == "1" and not dump
            if bool(nt) != stream or len(nt) > int(projections) or set(nt) - {"b128", "dwordx4"}:
                failures.append(f"{variant}: unexpected non-temporal loads {nt}")
            # FP32 division also occurs in Down, which divides the weight scale by the input scale.
            int_div = INT_DIV.findall(body)
            if dense:
                if int_div:
                    failures.append(f"{output} {variant}: integer division instructions {sorted(set(int_div))}")
                if not re.search(r"\b[vs]_mul_hi_u32(?:_\w+)?\b", body):
                    failures.append(f"{output} {variant}: missing unsigned multiply-high for dense strips")
            elif not dump and not int_div:
                failures.append(f"{output} {variant}: persistent positive control matched no integer division instructions")
            if projections == 2 and not dump:
                # Two V_PERMs build each FP16 pair word of the P weight and MT activation operands.
                # One scale shuffle per projection crosses lanes through LDS; RDNA3.5 also copies
                # each operand word across half-waves. An unrolled loop repeats all of it per K step.
                # One projection with several M tiles is not audited: its shortest WMMA loop is the one-WMMA M loop.
                loop = k_loop(isa(text, name, match.start()))
                wmmas = sum(op.startswith("v_wmma") for op in loop)
                unit = projections * int(mt)
                perms = sum(op.startswith("v_perm_b32") for op in loop)
                shuffles = sum(op.startswith("ds_bpermute") for op in loop)
                operands = projections + int(mt)
                # W4A16 packs each scaled weight pair with one more V_PERM.
                # BF16 inputs cross half-waves directly from the vector load.
                min_perms = 12 * projections if w4a16 else 8 * operands
                want = projections + (4 * operands if args.target == "gfx1151" else 2 * int(mt) * w4a16)
                if not wmmas or wmmas % unit:
                    failures.append(f"{output} {variant}: K-loop holds {wmmas} WMMA, expected a positive multiple of {unit}")
                else:
                    steps = wmmas // unit
                    # Without the LDS scale table (has_scale_table), gfx1201 decodes each activation scale with one hardware convert.
                    table = int(tables) << int(window) <= 8192 or (tables == "1" and mt == "4")
                    cvts = sum(op.startswith("v_cvt_f32_fp8") for op in loop)
                    if w4a16 and cvts:
                        failures.append(f"{output} {variant}: unexpected activation scale conversion")
                    if not w4a16 and args.target == "gfx1201" and not table and cvts < int(mt) * steps:
                        failures.append(f"{output} {variant}: K-loop of {steps} steps has {cvts} v_cvt_f32_fp8 (expected at least {int(mt) * steps})")
                    if perms < min_perms * steps or shuffles > want * steps:
                        failures.append(f"{output} {variant}: K-loop of {wmmas} WMMA ({steps} steps) has {perms} v_perm_b32 "
                                        f"(expected at least {min_perms * steps}) and {shuffles} ds_bpermute (expected at most {want * steps})")
            key = (dense, output, variant)
            if key in producers:
                failures.append(f"duplicate producer {name}")
            producers[key] = occupancy[name], regs
            if args.baseline and not dense and output == "bf16":
                # Older W4A4 symbols have no Bf16Act template argument.
                old = name[:producer.end()-5] + name[producer.end()-1:]
                before = baseline.pop(name if name in baseline else old, None)
                after = isa(text, name, match.start()), next_free
                if before is None:
                    failures.append(f"{variant}: missing BF16/dump producer in baseline")
                elif before != after:
                    failures.append(f"{variant}: BF16/dump producer ISA or VGPR allocation changed "
                                    f"(instructions {len(before[0])} -> {len(after[0])}, VGPRs {before[1]} -> {after[1]})")
            print(args.target, *variant, lds, regs, next_free, private, sgprs, vgprs, scalar_regs, occupancy[name],
                  "dump" if dump else output, "dense_kernel" if dense else "kernel", sep=",", flush=True)
        if reducers != {(mode, p, v) for mode, p in (("bf16", 1), ("bf16", 2), ("quant", 2), ("token_sum", 1))
                        for v in (1, 4)}:
            failures.append(f"unexpected reducers {reducers}")
        ops = ((1, "bf16"), (2, "bf16"), (2, "quant"), (1, "partials"),
               (1, "w4a16"), (2, "w4a16"), (1, "w4a16_partials"))
        expected = {(dense, output, (l, p, nt, mt, dump))
                    for p, output in ops for dense in (False, True) for dump in (0, 1)
                    if (not dump or (not dense and output == "bf16")) and (not dense or not output.endswith("partials"))
                    for l in range(10, 15) for nt in range(1, p + 1) for mt in ((1,) if dump else (1, 2, 4))}
        if producers.keys() != expected:
            failures.append(f"missing or unexpected producers: {sorted(producers.keys() ^ expected)}")
        # A dense kernel must keep as many waves resident as its persistent counterpart. Raw VGPR counts
        # are stricter than that: 190 and 191 VGPRs allocate the same registers (#2600).
        for (dense, output, variant), (waves, regs) in producers.items():
            persistent = producers.get((False, output, variant))
            if dense and persistent is not None and waves < persistent[0]:
                failures.append(f"{output} {variant}: dense occupancy {waves} ({regs} VGPRs) is below "
                                f"persistent occupancy {persistent[0]} ({persistent[1]} VGPRs)")
        if baseline:
            failures.append(f"missing baseline kernels {sorted(baseline)}")
        failures += sum_routes_failures(text, args.target)
        failures += route_kernel_failures(text)
        failures += gather_failures(text, args.target, set(range(10, 15)), 8)
        if failures:
            raise ValueError("\n".join(failures))
        if args.baseline:
            same = sum(not dense and output == "bf16" for dense, output, _ in producers)
            print(f"PASS {args.target}: {same} identical BF16/dump producer instruction streams and VGPR allocations")
        print(f"PASS {args.target}: {len(producers)} producer variants passed the ISA and resource checks", flush=True)
        if not args.compile_only:
            binary = Path(tmp) / "test_rdna_regdirect_a4"
            subprocess.run([*common, "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
