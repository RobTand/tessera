"""Check a Wave32 code object and measure its arithmetic on gfx1201."""
import argparse
from hashlib import sha256
from itertools import groupby, permutations, product
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

ARCHES = ("gfx1151", "gfx1201")
SCHEMA = "tessera.rdna-wmma-arith-receipt.v1"
RNE_BITS = [0x4b800000, 0x4b800002, 0xcb800000, 0xcb800002]
OPCODE = "v_wmma_f32_16x16x16_"
TRIPLES = tuple(permutations(range(16), 3))
EPS = (-10, -14, -18)
ATOM = struct.Struct("<16H16Hf")
RESULT = struct.Struct("<II")


def require(ok, field):
    if not ok:
        raise ValueError(f"invalid RDNA arithmetic evidence for {field}")


def kernels(arch):
    ops = {kind: [OPCODE + kind] for kind in ("f16", "bf16", *(("fp8_fp8",) if arch == "gfx1201" else ()))}
    ops["folded_f16"] = [OPCODE + "f16"]
    for dtype in ("bf16", "f16"):
        ops["fp8_" + dtype] = ["load128", "store64"]
        ops["e2m1_" + dtype] = ["load64", "store16"]
    return ops


def fbits(v):
    return int.from_bytes(struct.pack("<f", v), "little")


def hbits(v):
    return int.from_bytes(struct.pack("<e", v), "little")


def e4(byte):
    mag = byte & 127
    if mag == 127:
        return math.nan
    v = (mag & 7) * 2.**-9 if mag < 8 else (8 + (mag & 7)) * 2.**((mag >> 3) - 10)
    return -v if byte & 128 else v


E4 = {e4(b): b for b in range(256) if b & 127 not in (0, 127)}


def cases(kind):
    """Yield the input bytes and exact represented result for one WMMA atom."""
    def record(terms, c=0):
        a, b = [0] * 16, [0] * 16
        for k, left, right in terms:
            a[k], b[k] = left, right
        return ATOM.pack(*a, *b, c)

    if kind == "folded_f16":
        mags = (0., .5, 1., 1.5, 2., 3., 4., 6.)
        for scale, n in product(range(256), range(16)):
            val = math.copysign(mags[n & 7], -1 if n & 8 else 1) * e4(scale)
            yield "fold", (scale, val), record([(0, n, scale)])
        return
    if kind == "fp8_fp8":
        subs = (*range(1, 8), *range(129, 136))
        finite = [b for b in range(256) if b & 127 != 127]
        for label, pairs in (
            ("subnormal_pairs_exact", product(subs, repeat=2)),
            ("subnormal_controls_exact", ((a, b) for v, other in product(subs, (0x38, 0x7e))
                                          for a, b in ((v, other), (other, v)))),
            ("negative_zero_exact", ((a, b) for v in finite for a, b in ((128, v), (v, 128)))),
            ("nan_f32_bits", ((a, b) for nan, v in product((127, 255), (0, 0x38))
                              for a, b in ((nan, v), (v, nan)))),
        ):
            for a, b in pairs:
                yield label, fbits(e4(a) * e4(b) + 0.), record([(0, a, b)])
    encode = E4.__getitem__ if kind == "fp8_fp8" else hbits if kind == "f16" else lambda v: fbits(v) >> 16

    def dot(terms, c=0):
        return record([(k, encode(a), encode(b)) for k, a, b in terms], c)

    for sign in (1, -1):
        for offset in (0, 2):
            yield "rounding_f32_bits", None, dot([(0, sign, 1)], sign * (2**24 + offset))
    for gap in range(35):
        exp = 16 - gap
        tiny = (2.**(exp // 2), 2.**(exp - exp // 2))
        yield "alignment", (gap, fbits(2.**exp)), dot([(0, 256, 256), (1, -256, 256), (2, *tiny)])
    for label, large, small in [("cancellation_a_exact", 6, (.5, .5)),
                                *((str(e), 256, (2.**(e // 2), 2.**(e // 2))) for e in EPS)]:
        a, b = encode(large), encode(-large)
        u, v = map(encode, small)
        want = fbits(math.prod(small))
        for i, j, k in TRIPLES:
            yield label, want, record([(i, a, a), (j, b, a), (k, u, v)])


def quiet_nan(bits):
    return type(bits) is int and 0 <= bits < 2**32 and bits & 0x7fc00000 == 0x7fc00000


def groups(mask):
    # The number of surviving triples for k changes at each sequential group boundary.
    counts = [0] * 16
    for n, (_, _, k) in enumerate(TRIPLES):
        counts[k] += (mask >> n) & 1
    return [list(run) for _, run in groupby(range(16), key=counts.__getitem__)]


def summarize(kind, inputs, raw):
    require(len(raw) == len(inputs) * RESULT.size, kind + " output bytes")
    out = {}
    masks = {str(e): 0 for e in EPS}
    counts = dict.fromkeys(masks, 0)
    for (label, want, _), (bits, folded) in zip(inputs, RESULT.iter_unpack(raw)):
        if label == "fold":
            scale, v = want
            if math.isnan(v):
                require(quiet_nan(bits) and folded & 0x7e00 == 0x7e00, "folded NaN")
                out["nan_cases"] = out.get("nan_cases", 0) + 1
                continue
            for domain in (("signed", "unsigned") if scale < 128 else ("signed",)):
                for field, ok in (("conversion", folded == hbits(v)), ("wmma", bits == fbits(v + 0.))):
                    key = domain + "_" + field + "_exact"
                    out[key] = out.get(key, 0) + int(ok)
        elif label in ("rounding_f32_bits", "nan_f32_bits"):
            out.setdefault(label, []).append(bits)
        elif label == "alignment":
            gap, eps = want
            require(bits in (eps, 0), f"{kind} alignment gap {gap}, got {bits:#010x}")
            out.setdefault("retained_gaps" if bits == eps else "lost_gaps", []).append(gap)
        elif label in masks:
            require(bits in (want, 0), f"{kind} 2^{label} triple {TRIPLES[counts[label]]}, got {bits:#010x}")
            masks[label] |= int(bits == want) << counts[label]
            counts[label] += 1
        else:
            out[label] = out.get(label, 0) + int(bits == want)
    if kind != "folded_f16":
        out["rounding_mode"] = "rne" if out["rounding_f32_bits"] == RNE_BITS else "unknown"
        out["alignment_bits"] = len(out.get("retained_gaps", ()))
        out["cancellation_b"] = {p: dict(exact=m.bit_count(), mask=m.to_bytes(420, "little").hex())
                                 for p, m in masks.items()}
        out["k_groups"] = groups(masks["-10"])
    return out


def validate(receipt, *, arch, mode):
    """Check the receipt against the requested compile or execution scope."""
    require(arch in ARCHES and mode in ("compile-only", "live"), "requested scope")
    require(mode != "live" or arch == "gfx1201", "gfx1151 is compile-only")
    live = mode == "live"
    fields = {"schema", "mode", "arch", "compiler", "code_object_sha256", "source_sha256", "quant_input_types", "kernels"}
    require(isinstance(receipt, dict) and set(receipt) == fields | ({"device", "probes"} if live else set()), "fields")
    require((receipt["schema"], receipt["arch"], receipt["mode"]) == (SCHEMA, arch, mode), "scope")
    require(isinstance(receipt["compiler"], str) and receipt["compiler"].strip(), "compiler")
    require(isinstance(receipt["code_object_sha256"], str) and re.fullmatch("[0-9a-f]{64}", receipt["code_object_sha256"]), "SHA-256")
    sources = receipt["source_sha256"]
    require(isinstance(sources, dict) and set(sources) == {"rdna_wmma.cuh", "rdna_quant.cuh", "test_rdna_wmma_arith.hip"}
            and all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in sources.values()), "source SHA-256")
    require(receipt["quant_input_types"] in (["c10::BFloat16", "c10::Half"], ["hip_bfloat16", "_Float16"]), "quant input types")
    expected = kernels(arch)
    require(isinstance(receipt["kernels"], dict) and receipt["kernels"].keys() == expected.keys(), "kernel population")
    for name, isa in expected.items():
        row = receipt["kernels"][name]
        fields = ("vgprs", "sgprs", "private_bytes", "vgpr_spills", "sgpr_spills")
        require(isinstance(row, dict) and set(row) == {"isa", *fields}, name + " fields")
        require(row["isa"] == isa, f"{name} ISA, found {row['isa']}, require {isa}")
        for field in fields:
            n = row.get(field)
            require(type(n) is int and (n > 0 if field in ("vgprs", "sgprs") else n == 0), f"{name} {field}={n}")
    if not live:
        return
    device, probes = receipt["device"], receipt["probes"]
    require(isinstance(device, dict) and device.get("arch") == arch and device.get("wave_size") == 32
            and isinstance(device.get("name"), str) and device["name"].strip(), "live device")
    require(isinstance(probes, dict) and set(probes) == {"fp8_fp8", "f16", "bf16", "folded_f16"}, "probes")
    require(probes["folded_f16"] == dict(unsigned_conversion_exact=2032, signed_conversion_exact=4064,
            unsigned_wmma_exact=2032, signed_wmma_exact=4064, nan_cases=32), "folded_f16")
    for kind in ("fp8_fp8", "f16", "bf16"):
        p = probes[kind]
        require(isinstance(p, dict), kind)
        require(p.get("rounding_mode") == "rne" and p.get("rounding_f32_bits") == RNE_BITS, kind + " RNE")
        require(p.get("alignment_bits") == 25 and p.get("retained_gaps") == list(range(25))
                and p.get("lost_gaps") == list(range(25, 35)), kind + " alignment")
        width = 8 if kind == "fp8_fp8" else 4
        require(p.get("k_groups") == [list(range(i, i + width)) for i in range(0, 16, width)], kind + " K groups")
        require(p.get("cancellation_a_exact") == len(TRIPLES), kind + " cancellation A")
        mask = sum(1 << n for n, (i, j, k) in enumerate(TRIPLES) if k // width > max(i, j) // width)
        want = dict(exact=mask.bit_count(), mask=mask.to_bytes(420, "little").hex())
        require(p.get("cancellation_b") == {str(e): want for e in EPS}, kind + " cancellation B")
    p = probes["fp8_fp8"]
    require((p.get("subnormal_pairs_exact"), p.get("subnormal_controls_exact"), p.get("negative_zero_exact"))
            == (196, 56, 508), "FP8 subnormals and signed zero")
    nans = p.get("nan_f32_bits")
    require(isinstance(nans, list) and len(nans) == 8 and all(map(quiet_nan, nans)), "FP8 quiet NaNs")


def inspect(arch, notes, disassembly):
    memory_ops = {"load128": r"load_(?:b128|dwordx4)", "load64": r"load_(?:b64|dwordx2)",
                  "store64": r"store_(?:b64|dwordx2)", "store16": r"store_(?:b16|short)"}
    bodies = dict(re.findall(r"(?ms)^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)", disassembly))
    require(re.search(r"amdhsa.target:\s+[\'\"]?amdgcn-amd-amdhsa--" + arch + r"\b", notes), "ELF target " + arch)
    result = {}
    for entry in re.split(r"(?m)^  - (?=\.)", notes.partition("amdhsa.kernels:")[2])[1:]:
        metadata = dict(re.findall(r"(?m)^    \.(\w+):\s+(\S+)", entry))
        symbol = metadata["name"]
        require(metadata.get("wavefront_size") == "32", symbol + " wave size")
        name = symbol
        if "rdna_fp8_per_token_dynamic_kernel" in name or "rdna_e2m1_group16_ue4m3_static_kernel" in name:
            dtype = "bf16" if "bfloat16" in name.lower() else "f16"
            name = ("fp8_" if "rdna_fp8" in name else "e2m1_") + dtype
        body = bodies.get(symbol, "")
        require(name in kernels(arch) and name not in result and body, "code object symbol " + symbol)
        isa = []
        for op in kernels(arch)[name]:
            pattern = (r"\b(?:global|flat|buffer)_" + memory_ops[op] + r"\b" if op in memory_ops
                       else r"\b" + op + r"\b")
            if re.search(pattern, body):
                isa.append(op)
        result[name] = dict(isa=isa, vgprs=int(metadata["vgpr_count"]), sgprs=int(metadata["sgpr_count"]),
                            private_bytes=int(metadata["private_segment_fixed_size"]),
                            vgpr_spills=int(metadata["vgpr_spill_count"]), sgpr_spills=int(metadata["sgpr_spill_count"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=ARCHES)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--torch-include", type=Path, help="installed Torch headers for the production quantizer types")
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if args.arch == "gfx1151" and not args.compile_only:
        parser.error("gfx1151 requires --compile-only")
    here = Path(__file__).resolve().parent
    hipcc = shutil.which("hipcc")
    if not hipcc:
        parser.error("hipcc is required on PATH")
    roots = [Path(hipcc).resolve().parents[1], Path(os.environ.get("ROCM_PATH", "/opt/rocm"))]
    search = os.pathsep.join(str(r / d) for r in roots for d in ("llvm/bin", "lib/llvm/bin", "bin"))
    def llvm(tool):
        prog = shutil.which(tool, path=search + os.pathsep + os.environ["PATH"])
        if not prog:
            parser.error(f"{tool} is required with hipcc")
        return prog

    sources = (here / "test_rdna_wmma_arith.hip", here.parents[1] / "src/tessera/serving/csrc/rdna_quant.cuh",
               here.parents[1] / "src/tessera/serving/csrc/rdna_wmma.cuh")
    common = [hipcc, f"--offload-arch={args.arch}", "-std=c++17", "-O2", "-fno-fast-math",
              "-I" + str(sources[1].parent), sources[0]]
    include = args.torch_include
    if include is None and (spec := importlib.util.find_spec("torch")) is not None:
        include = Path(spec.origin).parent / "include"
    quant_flags = [] if include is None else ["-I" + str(include), "-DARITH_TORCH_TYPES", "-DUSE_ROCM"]
    with TemporaryDirectory() as tmp:
        obj, exe = (Path(tmp) / f for f in ("arithmetic.hsaco", "run"))
        subprocess.run([*common, *quant_flags, "--genco", "--no-gpu-bundle-output", "-o", obj], check=True)
        notes = subprocess.check_output([llvm("llvm-readobj"), "--notes", obj], text=True)
        isa = subprocess.check_output([llvm("llvm-objdump"), "-d", f"--mcpu={args.arch}", obj], text=True)
        version = subprocess.check_output([hipcc, "--version"], text=True).splitlines()
        receipt = dict(schema=SCHEMA, arch=args.arch, mode="compile-only",
                       source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                       quant_input_types=["c10::BFloat16", "c10::Half"] if include else ["hip_bfloat16", "_Float16"],
                       compiler="\n".join(line for line in version if "version" in line.lower()),
                       code_object_sha256=sha256(obj.read_bytes()).hexdigest(), kernels=inspect(args.arch, notes, isa))
        validate(receipt, arch=args.arch, mode="compile-only")
        if not args.compile_only:
            subprocess.run([*common, "-DARITH_DRIVER", "-o", exe], check=True)
            receipt.update(mode="live", probes={})
            for kind in ("f16", "bf16", "fp8_fp8", "folded_f16"):
                inputs = list(cases(kind))
                data = struct.pack("<I", len(inputs)) + b"".join(row for _, _, row in inputs)
                arch, name, wave, raw = subprocess.check_output([exe, obj, kind], input=data).split(b"\n", 3)
                device = dict(arch=arch.decode().split(":")[0], name=name.decode(), wave_size=int(wave))
                require(device == receipt.setdefault("device", device), "device across launches")
                receipt["probes"][kind] = summarize(kind, inputs, raw)
            validate(receipt, arch=args.arch, mode="live")
        args.json_out.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
