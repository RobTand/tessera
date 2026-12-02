"""Check a Wave32 code object and measure its arithmetic on the selected RDNA device."""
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
STRIX_TIES = [0x4b800000, 0x4b800002, 0xcb800000, 0xcb800001]
# Positive factors at K=0 and the K index of the negative product.
BIAS_CASES = ((1, 1, 1), (1, 1, 15), (2, 2, 1), (4, 4, 1), (36, 1, 1), (6, 6, 1))
MODELS = {"gfx1201": "gfx1201.wmma.rne.v1", "gfx1151": "gfx1151.wmma.ones_complement.v1"}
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

    for a, b, j in BIAS_CASES:
        yield "dot_cancel_f32_bits", (a, b, j), dot([(0, a, b), (j, -a, b)])
        if j == 1:
            yield "accumulator_cancel_f32_bits", None, dot([(0, a, b)], -(a * b))
    for sign in (1, -1):
        for offset in (0, 2):
            yield "rounding_f32_bits", None, dot([(0, sign, 1)], sign * (2**24 + offset))
    for gap in range(35):
        exp = 16 - gap
        tiny = (2.**(exp // 2), 2.**(exp - exp // 2))
        yield "alignment", (gap, fbits(2.**exp)), dot([(0, 256, 256), (1, -256, 256), (2, *tiny)])
    for label, left, right, small in [("cancellation_a_exact", 36, 1, (.5, .5)),
                                       *((str(e), 256, 256, (2.**(e // 2), 2.**(e // 2))) for e in EPS)]:
        a, neg, b = map(encode, (left, -left, right))
        u, v = map(encode, small)
        want = fbits(math.prod(small))
        for i, j, k in TRIPLES:
            yield label, want, record([(i, a, b), (j, neg, b), (k, u, v)])


def quiet_nan(bits):
    return type(bits) is int and 0 <= bits < 2**32 and bits & 0x7fc00000 == 0x7fc00000


def groups(mask):
    # The number of surviving triples for k changes at each sequential group boundary.
    counts = [0] * 16
    for n, (_, _, k) in enumerate(TRIPLES):
        counts[k] += (mask >> n) & 1
    return [list(run) for _, run in groupby(range(16), key=counts.__getitem__)]


def float_words(words, count, label):
    require(isinstance(words, list) and len(words) == count and
            all(type(b) is int and 0 <= b < 2**32 for b in words), label)
    values = [struct.unpack("<f", struct.pack("<I", b))[0] for b in words]
    require(all(map(math.isfinite, values)), label + " finite results")
    return values


def strix_residuals(traces):
    expect = {"a": (.25, 36), **{str(e): (2.**e, 65536) for e in EPS}}
    require(isinstance(traces, dict) and traces.keys() == expect.keys(), "cancellation traces")
    peaks = {}
    for label, (eps, large) in expect.items():
        vals = float_words(traces[label], len(TRIPLES), label + " triples")
        peak = max(abs(v - eps) for v in vals)
        require(peak <= 2.**-22 * (2 * large + eps), f"{label} cancellation residual {peak}")
        peaks[label] = peak
    return peaks


def summarize(kind, inputs, raw, *, arch):
    require(len(raw) == len(inputs) * RESULT.size, kind + " output bytes")
    out, traces = {}, {}
    for (label, want, _), (bits, folded) in zip(inputs, RESULT.iter_unpack(raw)):
        if label == "fold":
            scale, v = want
            if math.isnan(v):
                require(quiet_nan(bits) and folded & 0x7e00 == 0x7e00, "folded NaN")
                out["nan_cases"] = out.get("nan_cases", 0) + 1
                continue
            exact = bits == fbits(v + 0.)
            if v > 0:
                out["positive_wmma_exact"] = out.get("positive_wmma_exact", 0) + int(exact)
            for domain in (("signed", "unsigned") if scale < 128 else ("signed",)):
                for field, ok in (("conversion", folded == hbits(v)), ("wmma", exact)):
                    key = domain + "_" + field + "_exact"
                    out[key] = out.get(key, 0) + int(ok)
        elif label.endswith("_f32_bits"):
            out.setdefault(label, []).append(bits)
            if label == "dot_cancel_f32_bits":
                out.setdefault("dot_cancel_inputs", []).append(list(want))
        elif label == "alignment" or label == "cancellation_a_exact" or label in ("-10", "-14", "-18"):
            traces.setdefault("a" if label == "cancellation_a_exact" else label, []).append(bits)
        else:
            out[label] = out.get(label, 0) + int(bits == want)
    if kind == "folded_f16":
        return out
    ties = out["rounding_f32_bits"]
    out["rounding_mode"] = ("rne" if ties == RNE_BITS else "asymmetric" if ties == STRIX_TIES
                            else "unclassified")
    alignment = traces.pop("alignment")
    if arch == "gfx1151":
        out.update(alignment_f32_bits=alignment, cancellation_f32_bits=traces, max_abs_residual=strix_residuals(traces))
        return out
    for gap, bits in enumerate(alignment):
        eps = fbits(2.**(16-gap))
        require(bits in (eps, 0), f"{kind} alignment gap {gap}, got {bits:#010x}")
        out.setdefault("retained_gaps" if bits == eps else "lost_gaps", []).append(gap)
    out["alignment_bits"] = len(out.get("retained_gaps", ()))
    out["cancellation_a_exact"] = traces.pop("a").count(fbits(.25))
    out["cancellation_b"] = {}
    for p, values in traces.items():
        eps = fbits(2.**int(p))
        require(all(v in (0, eps) for v in values), f"{kind} 2^{p} cancellation B")
        mask = sum(1 << n for n, v in enumerate(values) if v == eps)
        out["cancellation_b"][p] = dict(exact=mask.bit_count(), mask=mask.to_bytes(420, "little").hex())
        if p == "-10":
            out["k_groups"] = groups(mask)
    return out


def validate(receipt, *, arch, mode):
    """Check the receipt against the requested compile or execution scope."""
    require(arch in ARCHES and mode in ("compile-only", "live"), "requested scope")
    live = mode == "live"
    fields = {"schema", "mode", "arch", "compiler", "code_object_sha256", "source_sha256", "quant_input_types", "kernels"}
    require(isinstance(receipt, dict) and set(receipt) == fields | ({"device", "probes", "arithmetic_model"} if live else set()), "fields")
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
        wmma = isa[0].startswith(OPCODE)
        order = {"last_wmma_line", "first_exec_write_line"} if wmma else set()
        require(isinstance(row, dict) and set(row) == {"isa", *fields} | order, name + " fields")
        require(row["isa"] == isa, f"{name} ISA, found {row['isa']}, require {isa}")
        if wmma:
            last, first = row["last_wmma_line"], row["first_exec_write_line"]
            require(type(last) is int and last > 0 and (first is None or type(first) is int and first > last),
                    name + " WMMA instruction order")
        for field in fields:
            n = row.get(field)
            require(type(n) is int and (n > 0 if field in ("vgprs", "sgprs") else n == 0), f"{name} {field}={n}")
    if not live:
        return
    device, probes = receipt["device"], receipt["probes"]
    require(isinstance(device, dict) and device.get("arch") == arch and device.get("wave_size") == 32
            and isinstance(device.get("name"), str) and device["name"].strip(), "live device")
    require(receipt["arithmetic_model"] == MODELS[arch], "arithmetic model for " + arch)
    native = {k for k, ops in expected.items() if ops[0].startswith(OPCODE)}
    require(isinstance(probes, dict) and set(probes) == native, "probes")
    fold = probes["folded_f16"]
    require(isinstance(fold, dict) and fold.get("positive_wmma_exact") == 1764 and fold.get("nan_cases") == 32,
            "folded positive products and NaNs")
    for prefix, total in (("unsigned", 2032), ("signed", 4064)):
        n = fold.get(prefix + "_wmma_exact")
        require(fold.get(prefix + "_conversion_exact") == total and type(n) is int and
                (n == total if arch == "gfx1201" else (882 if prefix == "unsigned" else 1764) <= n <= total),
                "folded_f16 " + prefix)
    for kind in native - {"folded_f16"}:
        p = probes[kind]
        require(isinstance(p, dict), kind)
        require(p.get("dot_cancel_inputs") == [list(case) for case in BIAS_CASES], kind + " dot cancellation inputs")
        dot_bits, c_bits = [], []
        for a, b, j in BIAS_CASES:
            exponent = math.floor(math.log2(abs(a))) + math.floor(math.log2(abs(b)))
            dot_bits.append(fbits(-2.**(exponent - 24)) if arch == "gfx1151" else 0)
            if j == 1:
                c_bits.append(fbits(2.**(exponent - 23)) if arch == "gfx1151" else 0)
        require(p.get("dot_cancel_f32_bits") == dot_bits, kind + " dot cancellation")
        require(p.get("accumulator_cancel_f32_bits") == c_bits, kind + " C cancellation")
        if arch == "gfx1151":
            float_words(p.get("rounding_f32_bits"), 4, kind + " rounding")
            require(p.get("rounding_mode") == "asymmetric" and p["rounding_f32_bits"] == STRIX_TIES,
                    kind + " asymmetric ties")
            for gap, value in enumerate(float_words(p.get("alignment_f32_bits"), 35, kind + " alignment")):
                eps = 2.**(16-gap)
                require(abs(value - eps) <= 2.**-22 * (2*65536 + eps), f"{kind} alignment gap {gap}")
            traces = p.get("cancellation_f32_bits")
            peaks = strix_residuals(traces)
            require(p.get("max_abs_residual") == peaks, kind + " maximum residual")
            for triple, word in (((0, 1, 2), 0x3e7fff82), ((0, 15, 8), 0x3e7fff80)):
                require(traces["a"][TRIPLES.index(triple)] == word, f"{kind} cancellation A {triple}")
            continue
        require(p.get("rounding_mode") == "rne" and p.get("rounding_f32_bits") == RNE_BITS, kind + " RNE")
        require(p.get("alignment_bits") == 25 and p.get("retained_gaps") == list(range(25))
                and p.get("lost_gaps") == list(range(25, 35)), kind + " alignment")
        width = 8 if kind == "fp8_fp8" else 4
        require(p.get("k_groups") == [list(range(i, i + width)) for i in range(0, 16, width)], kind + " K groups")
        require(p.get("cancellation_a_exact") == len(TRIPLES), kind + " cancellation A")
        mask = sum(1 << n for n, (i, j, k) in enumerate(TRIPLES) if k // width > max(i, j) // width)
        want = dict(exact=mask.bit_count(), mask=mask.to_bytes(420, "little").hex())
        require(p.get("cancellation_b") == {str(e): want for e in EPS}, kind + " cancellation B")
    if "fp8_fp8" not in native:
        return
    p = probes["fp8_fp8"]
    require((p.get("subnormal_pairs_exact"), p.get("subnormal_controls_exact"), p.get("negative_zero_exact"))
            == (196, 56, 508), "FP8 subnormals and signed zero")
    nans = p.get("nan_f32_bits")
    require(isinstance(nans, list) and len(nans) == 8 and all(map(quiet_nan, nans)), "FP8 quiet NaNs")


def inspect(arch, notes, disassembly):
    memory_ops = {"load128": r"load_(?:b128|dwordx4)", "load64": r"load_(?:b64|dwordx2)",
                  "store64": r"store_(?:b64|dwordx2)", "store16": r"store_(?:b16|short)"}
    bodies = dict(re.findall(r"(?ms)^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)", disassembly))
    exec_write = re.compile(r"\b(?:v_cmpx_\w+|s_\w*(?:saveexec|wrexec)_b(?:32|64)|"
                            r"s_(?!cmp|bitcmp|cbranch|store)\w+\s+exec(?:_lo|_hi)?\s*,)")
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
        body = re.sub(r"(?m)(?://|;).*$", "", bodies.get(symbol, ""))
        require(name in kernels(arch) and name not in result and body, "code object symbol " + symbol)
        isa = []
        order = {}
        for op in kernels(arch)[name]:
            pattern = (r"\b(?:global|flat|buffer)_" + memory_ops[op] + r"\b" if op in memory_ops
                       else r"\b" + op + r"\b")
            if re.search(pattern, body):
                isa.append(op)
                if op.startswith(OPCODE):
                    last = max(m.start() for m in re.finditer(pattern, body))
                    first = exec_write.search(body)
                    if first and first.start() < last:
                        raise ValueError(f"{name} writes EXEC with {first[0]} before its last WMMA")
                    order = dict(last_wmma_line=1 + body.count("\n", 0, last),
                                 first_exec_write_line=1 + body.count("\n", 0, first.start()) if first else None)
        result[name] = dict(isa=isa, vgprs=int(metadata["vgpr_count"]), sgprs=int(metadata["sgpr_count"]),
                            private_bytes=int(metadata["private_segment_fixed_size"]),
                            vgpr_spills=int(metadata["vgpr_spill_count"]), sgpr_spills=int(metadata["sgpr_spill_count"]), **order)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("arch", nargs="?", choices=ARCHES)
    target.add_argument("--target", choices=ARCHES)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--torch-include", type=Path, help="installed Torch headers for the production quantizer types")
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    args.arch = args.target or args.arch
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
            receipt.update(mode="live", probes={}, arithmetic_model=MODELS[args.arch])
            for kind, ops in kernels(args.arch).items():
                if not ops[0].startswith(OPCODE):
                    continue
                inputs = list(cases(kind))
                data = struct.pack("<I", len(inputs)) + b"".join(row for _, _, row in inputs)
                arch, name, wave, raw = subprocess.check_output([exe, obj, kind, args.arch], input=data).split(b"\n", 3)
                device = dict(arch=arch.decode().split(":")[0], name=name.decode(), wave_size=int(wave))
                require(device == receipt.setdefault("device", device), "device across launches")
                receipt["probes"][kind] = summarize(kind, inputs, raw, arch=args.arch)
            validate(receipt, arch=args.arch, mode="live")
        args.json_out.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
