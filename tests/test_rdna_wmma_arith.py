"""Check the RDNA arithmetic receipt with independent CPU controls."""
import copy
import itertools
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

DRIVER = Path(__file__).resolve().parent / "csrc/check_rdna_wmma_arith.py"
SUITE = Path(__file__).resolve().parents[1] / "experiments/bench_rdna_suite.py"


def control(arch, live):
    kinds = ["f16", "bf16"] + (["fp8_fp8"] if arch == "gfx1201" else [])
    kernels = {}
    for kind in [*kinds, "folded_f16"]:
        op = "v_wmma_f32_16x16x16_" + kind.removeprefix("folded_")
        kernels[kind] = dict(vgprs=12, sgprs=16, private_bytes=0, sgpr_spills=0, vgpr_spills=0,
                             last_wmma_line=4, first_exec_write_line=5, isa=[op])
    for dtype in ("bf16", "f16"):
        for quant, isa in [("fp8", ["load128", "store64"]), ("e2m1", ["load64", "store16"])]:
            kernels[f"{quant}_{dtype}"] = dict(vgprs=48, sgprs=24, private_bytes=0, sgpr_spills=0,
                                                vgpr_spills=0, isa=isa)
    receipt = dict(schema="tessera.rdna-wmma-arith-receipt.v1", arch=arch,
                   mode="live" if live else "compile-only", compiler="AMD clang version 21.0.0",
                   source_sha256=dict.fromkeys(("rdna_wmma.cuh", "rdna_quant.cuh", "test_rdna_wmma_arith.hip"), "03" * 32),
                   code_object_sha256="ab" * 32, quant_input_types=["hip_bfloat16", "_Float16"], kernels=kernels)
    if live:
        receipt["arithmetic_model"] = ("gfx1201.wmma.rne.v1" if arch == "gfx1201" else
                                       "gfx1151.wmma.ones_complement.v1")
        receipt["device"] = dict(arch=arch, name="RX 9070 XT" if arch == "gfx1201" else "Radeon 8060S", wave_size=32)
        probes = receipt["probes"] = {}
        for kind in kinds:
            group = 8 if kind == "fp8_fp8" else 4
            mask = sum(1 << n for n, (i, j, k) in enumerate(itertools.permutations(range(16), 3))
                       if k // group > max(i, j) // group).to_bytes(420, "little").hex()
            probes[kind] = dict(rounding_mode="rne", rounding_f32_bits=[0x4b800000, 0x4b800002, 0xcb800000, 0xcb800002],
                                alignment_bits=25, retained_gaps=list(range(25)), lost_gaps=list(range(25, 35)),
                                k_groups=[list(range(i, i + group)) for i in range(0, 16, group)],
                                cancellation_a_exact=3360,
                                cancellation_b={str(p): dict(exact=448 if group == 8 else 800, mask=mask)
                                                for p in (-10, -14, -18)})
        dot_inputs = [[1, 1, 1], [1, 1, 15], [2, 2, 1], [4, 4, 1], [36, 1, 1], [6, 6, 1]]
        for kind in kinds:
            probes[kind].update(dot_cancel_inputs=dot_inputs, dot_cancel_f32_bits=[0]*6, accumulator_cancel_f32_bits=[0]*5)
        if arch == "gfx1151":
            index = tuple(itertools.permutations(range(16), 3)).index((0, 15, 8))
            triples = dict(a=[0x3e7fff82] * 3360, **{str(e): [0] * 3360 for e in (-10, -14, -18)})
            triples["a"][index] = 0x3e7fff80
            for kind in kinds:
                probes[kind] = dict(rounding_mode="asymmetric", rounding_f32_bits=[0x4b800000, 0x4b800002, 0xcb800000, 0xcb800001],
                                    dot_cancel_inputs=dot_inputs,
                                    dot_cancel_f32_bits=[0xb3800000, 0xb3800000, 0xb4800000, 0xb5800000, 0xb6000000, 0xb5800000],
                                    accumulator_cancel_f32_bits=[0x34000000, 0x35000000, 0x36000000, 0x36800000, 0x36000000],
                                    alignment_f32_bits=[int.from_bytes(struct.pack("<f", 2.**(16-i)), "little") for i in range(35)],
                                    cancellation_f32_bits=copy.deepcopy(triples),
                                    max_abs_residual=dict(a=2**-19, **{str(e): 2.**e for e in (-10,-14,-18)}))
        if "fp8_fp8" in probes:
            probes["fp8_fp8"].update(subnormal_pairs_exact=196, subnormal_controls_exact=56,
                                     negative_zero_exact=508, nan_f32_bits=[0x7fc00001] * 8)
        probes["folded_f16"] = dict(unsigned_conversion_exact=2032, signed_conversion_exact=4064,
                                    unsigned_wmma_exact=2032, signed_wmma_exact=4064, positive_wmma_exact=1764, nan_cases=32)
    return receipt


def test_receipt_scope_and_mutations():
    from csrc.check_rdna_wmma_arith import validate

    live = control("gfx1201", True)
    validate(live, arch="gfx1201", mode="live")
    for path, value in [
        (("schema",), "v0"), (("code_object_sha256",), "abc"), (("compiler",), ""),
        (("device", "arch"), "gfx1151"), (("device", "wave_size"), 64),
        (("kernels", "f16", "isa"), []), (("kernels", "folded_f16", "vgpr_spills"), 1),
        (("kernels", "folded_f16", "first_exec_write_line"), 3),
        (("kernels", "e2m1_bf16", "private_bytes"), 4), (("kernels", "fp8_f16", "sgpr_spills"), 2),
        (("kernels", "fp8_bf16", "isa"), ["store64"]), (("kernels", "bf16", "vgprs"), 0),
        (("probes", "fp8_fp8", "subnormal_pairs_exact"), 195),
        (("probes", "fp8_fp8", "negative_zero_exact"), 507),
        (("probes", "fp8_fp8", "nan_f32_bits"), [0x7f800001] * 8),
        (("probes", "folded_f16", "signed_conversion_exact"), 4063),
        (("probes", "f16", "alignment_bits"), 36), (("probes", "f16", "lost_gaps"), []),
        (("probes", "bf16", "rounding_f32_bits"), [0] * 4),
        (("probes", "f16", "cancellation_a_exact"), 3359),
        (("probes", "fp8_fp8", "k_groups"), [list(range(16))]),
        (("probes", "bf16", "cancellation_b", "-14", "mask"),
         live["probes"]["bf16"]["cancellation_b"]["-14"]["mask"][::-1]),
    ]:
        broken = copy.deepcopy(live)
        node = broken
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            validate(broken, arch="gfx1201", mode="live")
    for arch in ("gfx1151", "gfx1201"):
        compiled = control(arch, False)
        validate(compiled, arch=arch, mode="compile-only")
        scoped = copy.deepcopy(compiled)
        scoped["kernels"]["bf16"]["executed"] = True
        with pytest.raises(ValueError, match="fields"):
            validate(scoped, arch=arch, mode="compile-only")
        for field in ("device", "probes"):
            with pytest.raises(ValueError):
                validate({**compiled, field: live[field]}, arch=arch, mode="compile-only")
        with pytest.raises(ValueError):
            validate(compiled, arch=arch, mode="live")
    strix = control("gfx1151", True)
    validate(strix, arch="gfx1151", mode="live")
    for path, value in [
        (("arithmetic_model",), live["arithmetic_model"]),
        (("probes", "f16", "rounding_f32_bits"), live["probes"]["f16"]["rounding_f32_bits"]),
        (("probes", "bf16", "dot_cancel_inputs", 4), [6, 6, 1]),
        (("probes", "bf16", "dot_cancel_f32_bits", 5), 0xb6000000),
        (("probes", "f16", "accumulator_cancel_f32_bits", 4), 0x36800000),
        (("probes", "f16", "rounding_f32_bits", 2), 0xcb800001),
        (("probes", "f16", "cancellation_f32_bits", "a", 0), 0x3e7fff80),
        (("probes", "bf16", "cancellation_f32_bits", "-10", 100), 0x3f800000),
        (("probes", "f16", "max_abs_residual", "a"), 0.),
        (("probes", "folded_f16", "positive_wmma_exact"), 1763),
    ]:
        bad = copy.deepcopy(strix)
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            validate(bad, arch="gfx1151", mode="live")


def test_llvm_metadata_binds_opcodes_to_each_kernel():
    from csrc.check_rdna_wmma_arith import inspect, validate

    receipt = control("gfx1151", False)
    symbols = {"fp8_bf16": "rdna_fp8_per_token_dynamic_kernel_BFloat16",
               "fp8_f16": "rdna_fp8_per_token_dynamic_kernel_Half",
               "e2m1_bf16": "rdna_e2m1_group16_ue4m3_static_kernel_BFloat16",
               "e2m1_f16": "rdna_e2m1_group16_ue4m3_static_kernel_Half"}
    ops = {"load128": "global_load_b128", "load64": "global_load_b64",
           "store64": "global_store_b64", "store16": "global_store_b16"}
    metadata = "amdhsa.kernels:\n"
    disassembly = ""
    for i, (kernel, row) in enumerate(receipt["kernels"].items()):
        symbol = symbols.get(kernel, kernel)
        metadata += (f"  - .args: []\n    .name: {symbol}\n    .sgpr_count: 16\n    .vgpr_count: 12\n"
                     "    .private_segment_fixed_size: 0\n    .wavefront_size: 32\n"
                     "    .sgpr_spill_count: 0\n    .vgpr_spill_count: 0\n")
        disassembly += f"{i:016x} <{symbol}>:\n" + "".join(ops.get(op, op) + "\n" for op in row["isa"])
    metadata += "amdhsa.target: amdgcn-amd-amdhsa--gfx1151\namdhsa.version:\n  - 1\n  - 2\n"
    receipt["kernels"] = inspect("gfx1151", metadata, disassembly)
    validate(receipt, arch="gfx1151", mode="compile-only")
    receipt["kernels"] = inspect("gfx1151", metadata, disassembly.replace("global_load_b128", "global_load_b32", 1))
    with pytest.raises(ValueError, match="fp8_bf16 ISA"):
        validate(receipt, arch="gfx1151", mode="compile-only")
    with pytest.raises(ValueError, match="ELF target"):
        inspect("gfx1201", metadata, disassembly)


def test_binary_cases_and_scores_against_cpu_model():
    from csrc.check_rdna_wmma_arith import cases, summarize, validate
    from tessera.alphabet import E2M1_VALUES
    from tessera.fp8 import e4m3fn_decode

    e4 = [math.nan if b & 127 == 127 else math.copysign(float(abs(e4m3fn_decode(b))), -1 if b & 128 else 1)
          for b in range(256)]
    live = control("gfx1201", True)
    for kind in live["probes"]:
        rows = list(cases(kind))
        raw = bytearray()
        width = 8 if kind == "fp8_fp8" else 4
        if kind == "fp8_fp8":
            decode = e4.__getitem__
        elif kind == "bf16":
            decode = lambda v: struct.unpack("<f", struct.pack("<I", v << 16))[0]
        else:
            decode = lambda v: struct.unpack("<e", struct.pack("<H", v))[0]
        for _, _, data in rows:
            *words, c = struct.unpack("<32Hf", data)
            folded = 0
            if kind == "folded_f16":
                value = E2M1_VALUES[words[0]] * e4[words[16]]
                folded = int.from_bytes(struct.pack("<e", value), "little")
                c += value
            else:
                products = [decode(a) * decode(b) for a, b in zip(words[:16], words[16:])]
                for start in range(0, 16, width):
                    terms = [c, *products[start:start+width]]
                    if any(map(math.isnan, terms)):
                        c = math.nan
                        break
                    peak = max(map(abs, terms))
                    quantum = 2.**(math.frexp(peak)[1] - 25)
                    c = sum(math.trunc(t / quantum) * quantum for t in terms)
                    c = struct.unpack("<f", struct.pack("<f", c))[0]
            raw.extend(struct.pack("<fI", c, folded))
        live["probes"][kind] = summarize(kind, rows, raw, arch="gfx1201")
    validate(live, arch="gfx1201", mode="live")

    strix = control("gfx1151", True)
    known = strix["probes"]["f16"]
    rows = list(cases("f16"))
    samples = {name: iter(values) for name, values in known.items() if name.endswith("_f32_bits") and isinstance(values, list)}
    samples["alignment"] = samples.pop("alignment_f32_bits")
    samples.update({("cancellation_a_exact" if name == "a" else name): iter(vals)
                    for name, vals in known["cancellation_f32_bits"].items()})
    raw = bytearray()
    dot_inputs = []
    accumulator_inputs = []
    cancellation_a = []
    for name, _, data in rows:
        if name in ("dot_cancel_f32_bits", "accumulator_cancel_f32_bits"):
            *halves, c = struct.unpack("<32ef", data)
            terms = [(i, a, b) for i, (a, b) in enumerate(zip(halves[:16], halves[16:])) if a*b]
            i, a, b = terms[0]
            assert i == 0
            if name == "dot_cancel_f32_bits":
                assert len(terms) == 2 and terms[1][1:] == (-a, b) and c == 0
                dot_inputs.append([a, b, terms[1][0]])
            else:
                assert len(terms) == 1 and c == -(a*b)
                accumulator_inputs.append([a, b])
        if name == "cancellation_a_exact" and not cancellation_a:
            *halves, c = struct.unpack("<32ef", data)
            cancellation_a = [(a, b) for a, b in zip(halves[:16], halves[16:]) if a*b]
            assert c == 0
        raw.extend(struct.pack("<II", next(samples[name]), 0))
    assert dot_inputs == known["dot_cancel_inputs"]
    assert accumulator_inputs == [[1, 1], [2, 2], [4, 4], [36, 1], [6, 6]]
    assert cancellation_a == [(36, 1), (-36, 1), (.5, .5)]
    assert summarize("f16", rows, raw, arch="gfx1151") == known
    with pytest.raises(ValueError, match="output bytes"):
        summarize(kind, rows, raw[:-1], arch="gfx1201")


def test_a4_benchmark_uses_the_packed_scale_plane():
    torch = pytest.importorskip("torch")
    from experiments.bench_rdna_suite import a4_unit
    from tessera.kernel_window_gemv import repack_window_body
    from tessera.lane_planes import pack_scale_nibbles

    n, k = 12, 48
    rep = repack_window_body(torch.zeros((n//2, k), dtype=torch.uint8), (4,) * k)
    unit = a4_unit(torch, rep, torch.zeros(4096, dtype=torch.uint8), torch.Generator().manual_seed(7))
    stored = pack_scale_nibbles(torch.zeros((n, k//16), dtype=torch.uint8), n, k)
    assert unit.scale_plane.shape == stored.shape
    assert unit.scale_plane.dtype == stored.dtype


def test_benchmark_integrates_completed_work_and_enforces_peak():
    from experiments.bench_rdna_suite import memory, power_window
    from types import SimpleNamespace

    clock = [0.]
    calls = []

    def sync():
        clock[0] += .25

    window = power_window(lambda: calls.append(1), sync, lambda: 80 + 10*clock[0], 2., lambda: clock[0])
    assert window == dict(seconds=2., calls=len(calls), samples=9, joules=180., mean_watts=90.)
    assert len(calls) == 8 * 64
    api = SimpleNamespace(cuda=SimpleNamespace(memory_allocated=lambda: 32, max_memory_allocated=lambda: 61))
    assert memory(api, 61) == 61
    with pytest.raises(MemoryError, match="peak=61"):
        memory(api, 60)


@pytest.mark.parametrize("args,reason", [
    (["gfx1200", "--json-out", "receipt"], "invalid choice"),
    (["--target", "gfx1151", "gfx1201", "--json-out", "receipt"], "target"),
    (["--json-out", "receipt"], "required"),
    (["gfx1201"], "--json-out"),
])
def test_probe_cli_refuses_invalid_scope(args, reason, tmp_path):
    p = subprocess.run([sys.executable, DRIVER, *args], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 2 and reason in p.stderr
    assert not (tmp_path / "receipt").exists()


@pytest.mark.parametrize("mib", ["0", "64", "65", "nan"])
def test_benchmark_refuses_unsafe_limit(mib, tmp_path):
    p = subprocess.run([sys.executable, SUITE, "--max-live-mib", mib, "--json-out", "b.json",
                        "--markdown-out", "b.md"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 2 and "--max-live-mib" in p.stderr
    assert not (tmp_path / "b.json").exists()


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
def test_compiled_code_object(arch, tmp_path):
    from csrc.check_rdna_wmma_arith import validate

    if not shutil.which("hipcc"):
        pytest.skip("requires the ROCm HIP compiler and LLVM tools")
    path = tmp_path / "receipt.json"
    subprocess.run([sys.executable, DRIVER, arch, "--compile-only", "--json-out", path], check=True)
    validate(json.loads(path.read_text()), arch=arch, mode="compile-only")


@pytest.mark.parametrize("arch", ["gfx1201", "gfx1151"])
def test_live_code_object(arch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available() or (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != arch):
        pytest.skip(f"requires live ROCm {arch} silicon")
    from csrc.check_rdna_wmma_arith import validate

    path = tmp_path / "receipt.json"
    subprocess.run([sys.executable, DRIVER, "--target", arch, "--json-out", path], check=True)
    validate(json.loads(path.read_text()), arch=arch, mode="live")
