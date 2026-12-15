"""Audit the producer kernels' AMDGPU code objects for exact fp32 arithmetic (tessera#481).

Native: build ``window_viterbi.cu``, ``lut_fused.cu`` and ``tcq_viterbi.cu`` for ``arch``
through ``window_viterbi._load_cuda_extension`` (the loader and flags the encoder runs)
and audit the code object inside each built library.  No device is needed.
Triton: ``--triton-hsaco PATH...`` also audits each named code object of a kernel that the
three modules' ``_build`` returns (a Triton cache keeps ``<hash>/<kernel>.hsaco``; the caller
lists them).  Other Triton kernels (wire packing, for example) are not cost arithmetic; an
integer division by a runtime value lowers to a float reciprocal and an FMA there, exactly.

Each kernel must hold no float multiply-add (``v_fma*``, ``v_fmac*``, ``v_mad*_f*``,
``v_dot*``, a float ``v_wmma*`` or ``v_swmmac*``, the dual-issue and SALU spellings) and no
legacy or DX9-zero multiply, in either slot of a dual-issue line, and neither may any other
function in the code object's ``.text`` (a device function the compiler did not inline).
Each kernel must disassemble to at least one instruction, run wave32 with fp32 denormals
kept and round-to-nearest-even, and fit its static LDS plus the largest dynamic LDS its
launches request in 64 KiB.  A native kernel's dynamic LDS is the value, in its source, of
the constant that bounds its launches (``DYNAMIC_LDS``).  A Triton kernel's is the
``shared`` of the launch metadata ``<kernel>.json`` beside its code object, which must exist:
Triton's LDS is one external array, so the code object alone reads 0 bytes.  A native
kernel must also use no scratch.  Triton spills are
reported, not refused: the tests that pin the shipping tiles hold them
(``test_the_step_kernel_spills_at_no_rate_the_wire_can_carry``,
``test_no_kernel_spills_on_the_shipping_shapes``), and a cache also holds the tiles that
other tests force.  Prints one CSV row per kernel and per other function, and exits nonzero
on any failure.
"""
import argparse
import ast
from collections import Counter
import contextlib
import json
import operator
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

#: Workgroup LDS on gfx10..gfx12 (RDNA ISA reference guides).
LDS_BYTES = 64 * 1024
#: Per source: the nonzero dynamic-LDS arguments of its kernel launches, and per kernel the
#: source constant that bounds every request that reaches it.  A launch argument outside the
#: set fails, and each bound is read from the source, so raising the constant raises the audit.
DYNAMIC_LDS = {
    "window_viterbi.cu": ({"dyn_bytes", "kBf16SmemBytes"},
                          ((r"viterbi_a1_kernelINS_6A1SpecILi\d+ELi\d+ELi\d+ELb1E", "kBf16SmemBytes"),
                           (r"viterbi_fan_kernelINS_7FanSpecILi2ELi2ELi1E", "kIndexedFanSmemBytes"),
                           (r"9SingleFanINS_7FanSpecILi2ELi([12])ELi\1ELi\d+EEELb1E", "kIndexedFanSmemBytes"),
                           (r"viterbi_wide_kernel", "kBf16SmemBytes"))),
    "tcq_viterbi.cu": ({"dyn", "static_cast<size_t>(supers * 16 * 8)", "static_cast<size_t>(supers * 8 * 8)"},
                       ((r"tcq_viterbi_general_kernel", "kSmemScratchBytes"),        # dyn is per_col <= it
                        (r"tcq_viterbi_hot_kernelILi\d+ELb1E", "kHotChoiceSmemBytes"))),   # supers * BC * 8 <= it
    "lut_fused.cu": (set(), ()),
}
#: The operators of a namespace-scope integer ``constexpr`` in the native sources.
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.FloorDiv: operator.floordiv, ast.LShift: operator.lshift}
SRC = Path(__file__).resolve().parents[2] / "src"
PREFIX = {"window_viterbi.cu": "tessera_window_viterbi", "tcq_viterbi.cu": "tessera_tcq_viterbi",
          "lut_fused.cu": "tessera_lut_fused"}
#: A float multiply-add in any spelling and encoding suffix (``_e32``, ``_e64``, ``_dpp``),
#: a multiply whose zero rule is not IEEE, or a WMMA or sparse WMMA with a float result (every
#: one but ``_i32_``; LLVM 23 also spells ``bf16f32`` and ``scale_f32``).  Integer multiply-adds
#: carry no float type.
CONTRACTED = re.compile(r"^[sv]_\w*(?:fma|mad|mac|dot|legacy|dx9)\w*?_(?:b?f16|f32|f64)(?:_\w+)?$"
                        r"|^v_s?wmmac?_(?!i32_)")


def llvm(tool):
    return Path("/opt/rocm/llvm/bin") / tool


def code_object(library, arch, tmp):
    """The ``arch`` code object bundled in a HIP host library."""
    fat, co = tmp / f"{library.stem}.fatbin", tmp / f"{library.stem}.{arch}.co"
    subprocess.run([llvm("llvm-objcopy"), f"--dump-section=.hip_fatbin={fat}", library, tmp / "host.discard"],
                   check=True)
    subprocess.run([llvm("clang-offload-bundler"), "--unbundle", "--type=o", f"--input={fat}",
                    f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}", f"--output={co}"], check=True)
    return co


def descriptors(co):
    """``{kernel: compute_pgm_rsrc1}`` read from each 64-byte ``.kd`` kernel descriptor."""
    rodata = {}
    for line in subprocess.run([llvm("llvm-objdump"), "-s", "--section=.rodata", co],
                               capture_output=True, text=True, check=True).stdout.splitlines():
        if match := re.match(r"^ ([0-9a-f]+) (.{35})  ", line):
            rodata.update({int(match[1], 16) + i: b for i, b in enumerate(bytes.fromhex(match[2]))})
    out = {}
    for line in subprocess.run([llvm("llvm-readelf"), "-s", "--wide", co],
                               capture_output=True, text=True, check=True).stdout.splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[7].endswith(".kd"):
            base = int(fields[1], 16)
            out[fields[7][:-3]] = int.from_bytes(bytes(rodata[base + 48 + i] for i in range(4)), "little")
    return out


def dynamic_arguments(text):
    """The nonzero dynamic-LDS argument of every ``<<<grid, block, dynamic, stream>>>`` launch."""
    args = ([" ".join(a.split()) for a in launch.split(",")] for launch in re.findall(r"<<<(.*?)>>>", text, re.S))
    return {a[2] for a in args if len(a) == 4 and a[2] != "0"}


def constants(text):
    """``{name: value}`` of each namespace-scope integer ``constexpr`` of a ``.cu`` source.

    Each value is evaluated from the source's own expression: integer literals, earlier
    constants, ``+ - * / <<``, ``static_cast`` and ``sizeof`` of a fixed-width integer.
    """
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise ValueError(ast.dump(node))

    values = {}
    for name, expression in re.findall(r"(?m)^constexpr [\w:]+ (\w+) = ([^;]+);", text):
        expression = re.sub(r"sizeof\(u?int(\d+)_t\)", lambda m: str(int(m[1]) // 8),
                            re.sub(r"static_cast<\w+>", "", expression)).replace("/", "//")
        with contextlib.suppress(KeyError, ValueError, SyntaxError):
            values[name] = value(ast.parse(expression, mode="eval").body)
    return values


def native_dynamic(source, text):
    """``((kernel pattern, bytes), ...)``: the most dynamic LDS each kernel of ``source`` may request, the
    value in ``text`` of the constant that bounds its launches, and the failures."""
    arguments, bounds = DYNAMIC_LDS[source]
    values, failures = constants(text), []
    if (found := dynamic_arguments(text)) != arguments:
        failures.append(f"{source}: dynamic LDS launch arguments {sorted(found)}, "
                        f"DYNAMIC_LDS reads {sorted(arguments)}")
    failures += [f"{source}: {name} is not an integer constexpr" for _, name in bounds if name not in values]
    return tuple((pattern, values[name]) for pattern, name in bounds if name in values), failures


def triton_dynamic(hsaco):
    """The dynamic LDS of every launch of a Triton code object.

    It is ``shared`` in the launch metadata Triton writes beside the code object, which Triton's
    AMD driver passes to ``hipModuleLaunchKernel`` as the dynamic LDS.  Missing metadata stops the
    audit: the code object's static LDS does not hold Triton's LDS array.
    """
    meta = hsaco.with_suffix(".json")
    if not meta.is_file():
        raise SystemExit(f"{hsaco}: no Triton launch metadata {meta.name}, so its dynamic LDS is unknown")
    return (("", json.loads(meta.read_text())["shared"]),)


def mnemonics(disassembly):
    """``{symbol: Counter}``: the ``s_`` and ``v_`` mnemonics under each ``<symbol>:`` of ``llvm-objdump -d``
    text, a kernel or not, and both slots of a dual-issue line (``v_dual_add_f32 ... :: v_dual_fmac_f32 ...``)."""
    ops, counter = {}, None
    for line in disassembly.splitlines():
        if header := re.match(r"[0-9a-f]+ <([^>]+)>:$", line):
            counter = ops.setdefault(header[1], Counter())
        elif counter is not None:
            counter.update(re.findall(r"(?:^\s+|::\s*)([sv]_\w+)", line.split("//", 1)[0]))
    return ops


def judge(ops, kernels, rsrc1, dynamic, label, *, spills_fail=True):
    """One row per kernel of ``kernels`` (``amdhsa.kernels``), and the failures.

    ``ops`` is :func:`mnemonics` of the code object, ``rsrc1`` its :func:`descriptors`, and ``dynamic``
    the ``(kernel pattern, bytes)`` dynamic LDS of its launches.
    """
    rows, failures = [], []
    for helper in sorted(ops.keys() - {kernel[".name"] for kernel in kernels}):
        fused = sorted(op for op in ops[helper] if CONTRACTED.match(op))
        rows.append(dict(source=label, kernel=f"{helper} (not a kernel)", float_fma=";".join(fused) or "-"))
        failures += [f"{label} {helper} (not a kernel): float multiply-add {fused}"] if fused else []
    for kernel in kernels:
        name = kernel[".name"]
        fused = sorted(op for op in ops.get(name, ()) if CONTRACTED.match(op))
        word = rsrc1[name]
        round32, denorm32 = (word >> 12) & 3, (word >> 16) & 3
        static, private = kernel[".group_segment_fixed_size"], kernel[".private_segment_fixed_size"]
        dyn = max((nbytes for pattern, nbytes in dynamic if re.search(pattern, name)), default=0)
        spills = kernel[".sgpr_spill_count"] + kernel[".vgpr_spill_count"]
        row = dict(source=label, kernel=name, wave=kernel[".wavefront_size"], vgprs=kernel[".vgpr_count"],
                   static_lds=static, dynamic_lds=dyn, private=private, spills=spills,
                   round32=round32, denorm32=denorm32, float_fma=";".join(fused) or "-")
        rows.append(row)
        problems = [f"float multiply-add {fused}" if fused else "",
                    "no instruction disassembled" if not ops.get(name) else "",
                    f"wave{row['wave']}" if row["wave"] != 32 else "",
                    f"fp32 round mode {round32}, expected 0 (nearest even)" if round32 else "",
                    f"fp32 denorm mode {denorm32}, expected 3 (kept)" if denorm32 != 3 else "",
                    f"{private} private bytes and {spills} spills" if spills_fail and (private or spills) else "",
                    f"LDS {static} static + {dyn} dynamic exceeds {LDS_BYTES}" if static + dyn > LDS_BYTES else ""]
        failures += [f"{label} {name}: {p}" for p in problems if p]
    return rows, failures


def audit(co, arch, dynamic, label, *, spills_fail=True):
    """:func:`judge` the kernels of the code object ``co``."""
    text = subprocess.run([llvm("llvm-objdump"), "-d", f"--mcpu={arch}", co],
                          capture_output=True, text=True, check=True).stdout
    import yaml

    notes = subprocess.run([llvm("llvm-readelf"), "--notes", co], capture_output=True, text=True, check=True).stdout
    meta = yaml.safe_load(notes[notes.index("---"):].split("\n...", 1)[0])
    return judge(mnemonics(text), meta["amdhsa.kernels"], descriptors(co), dynamic, label, spills_fail=spills_fail)


def cost_kernels():
    """The names of the Triton kernels that the window, TCQ and LUT builders return."""
    from tessera import lut_fused, tcq_fused, window_viterbi

    built = [*window_viterbi._build(), *tcq_fused._build(), *vars(lut_fused._build()).values()]
    return {getattr(kernel, "fn", kernel).__name__ for kernel in built}


def triton_code_objects(paths, names):
    """The code objects in ``paths`` of a kernel in ``names``; none is a failure."""
    objects = sorted(path for path in paths if path.suffix == ".hsaco" and path.stem in names)
    if not objects:
        raise SystemExit(f"--triton-hsaco: no code object of {sorted(names)}, so nothing would be audited")
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", help="bare gfx target, e.g. gfx1201")
    parser.add_argument("--triton-hsaco", type=Path, nargs="+", help="also audit these Triton code objects")
    args = parser.parse_args()
    sys.path.insert(0, str(SRC))
    from tessera import window_viterbi

    rows, failures = [], []
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for source in DYNAMIC_LDS:
            path = SRC / "tessera" / "csrc" / source
            dynamic, bad = native_dynamic(source, path.read_text())
            failures += bad
            status, module = window_viterbi._load_cuda_extension(path, PREFIX[source], args.arch,
                                                                 default_ext_dir=str(tmp / "ext"))
            if status != "loaded":
                raise SystemExit(f"{source}: {status}: {module}")
            got, bad = audit(code_object(Path(module.__file__), args.arch, tmp), args.arch, dynamic, source)
            rows += got
            failures += bad
        for hsaco in triton_code_objects(args.triton_hsaco, cost_kernels()) if args.triton_hsaco else ():
            got, bad = audit(hsaco, args.arch, triton_dynamic(hsaco), f"triton:{hsaco.parent.name}", spills_fail=False)
            rows += got
            failures += bad
    header = max(rows, key=len)
    print(",".join(header))
    for row in rows:
        print(",".join(str(row.get(key, "-")) for key in header))
    kernels = sum("wave" in row for row in rows)
    print(f"{kernels} kernels, {len(rows) - kernels} other functions, {len(failures)} failures", flush=True)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
