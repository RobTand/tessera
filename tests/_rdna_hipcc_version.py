"""The compiler that the RDNA ISA audits accept: the serve compiler that the gfx1201 WMMA receipt attests."""
import json
from pathlib import Path
import re
import subprocess

RECEIPT = Path(__file__).resolve().parents[1] / "docs/measurements/numerics/gfx1201_wmma_arith_receipt.json"
TARGETS = ("gfx1151", "gfx1201")


def normalize_hipcc_version(output):
    """The version lines of `hipcc --version`, as `check_rdna_wmma_arith.py` writes the receipt `compiler`."""
    return "\n".join(line for line in output.splitlines() if "version" in line.lower())


def amd_clang_major(compiler):
    match = re.search(r"(?m)^AMD clang version (\d+)\.", compiler)
    return match and int(match[1])


def check_hipcc_version(observed, target, *, receipt_compiler=None):
    """Refuse the normalized `hipcc --version` text `observed` unless it is the serve compiler of `target`."""
    if target not in TARGETS:
        raise ValueError(f"unknown RDNA target {target!r}: expected one of {TARGETS}")
    expected = json.loads(RECEIPT.read_text()).get("compiler", "") if receipt_compiler is None else receipt_compiler
    major = amd_clang_major(expected)
    if major is None:
        raise ValueError(f"{RECEIPT.name}: no 'compiler' field with an 'AMD clang version' line")
    # gfx1151 has no receipt of its own. It needs a HIP release of the attested AMD clang major.
    if target == "gfx1201":
        ok, want = observed == expected, repr(expected)
    else:
        ok = amd_clang_major(observed) == major and re.search(r"(?m)^HIP version:", observed)
        want = f"a 'HIP version:' line and 'AMD clang version {major}.'"
    if not ok:
        raise ValueError(f"{target}: hipcc is {observed!r}, expected {want} from the serve compiler that "
                         f"{RECEIPT.name} attests. The ISA and occupancy audit does not support a host "
                         "compiler such as Ubuntu clang 21.")


def require_serve_hipcc(target):
    """Run `hipcc --version` and refuse a compiler that is not the serve compiler of `target`."""
    check_hipcc_version(normalize_hipcc_version(subprocess.check_output(["hipcc", "--version"], text=True)), target)
