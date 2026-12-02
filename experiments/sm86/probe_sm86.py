"""Run the native sm_86 probe, then time torch.mm on the same device."""
import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path


def parse_device(row):
    rows = list(csv.reader(row.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 3 or rows[0][1] != "8.6":
        raise ValueError(f"expected one sm_86 device, got {row!r}")
    name, _, driver = rows[0]
    return {"name": name, "arch": "sm_86", "driver": driver}


def products():
    for t in range(1, 29):
        exponent = 16 - t
        small = (2.0 ** (exponent // 2), 2.0 ** (exponent - exponent // 2))
        yield f"inner_{t}", 0, [(256, 256), small]
        yield f"chain_{t}", 65536, [small]
    for sign in (1, -1):
        yield f"round_{sign}", sign * 2**24, [(sign, 1), (sign, 2)]
        yield f"quarter_{sign}", 0, [(sign * 6, 6), (0.5, 0.5)]
        yield f"cancel36_{sign}", 0, [(sign * 6, 6), (-sign * 6, 6), (0.5, 0.5)]
    yield "cancel16", 0, [(256, 256), (-256, 256), (1 / 16, 1 / 16)]
    yield "e4m3_min_squared", 0, [(2**-9, 2**-9)]
    yield "f16_min_times_one", 0, [(2**-24, 1)]
    yield "bf16_min_scaled", 0, [(2**-133, 128)]


def gemms():
    import torch

    if torch.cuda.get_device_capability() != (8, 6):
        raise ValueError("torch.mm requires sm_86")
    n = 2048
    samples = {}
    gen = torch.Generator(device="cuda").manual_seed(86)
    for dtype in (torch.float16, torch.bfloat16):
        a, b = [torch.randn(n, n, device="cuda", dtype=dtype, generator=gen) for _ in range(2)]
        out = torch.empty_like(a)
        for _ in range(3):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()
        times = []
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            torch.mm(a, b, out=out)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        samples[str(dtype)] = {"ms": times, "tflops": 2 * n**3 / (statistics.median(times) * 1e9)}
        del a, b, out
    return {"torch": str(torch.__version__), "n": n, "gemms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    device = parse_device(subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader",
    ], text=True))
    inputs = [f"{name} {c} {len(ab)} " + " ".join(f"{a} {b}" for a, b in ab)
              for name, c, ab in products()]
    raw = subprocess.run([args.binary.resolve()], input="\n".join(inputs) + "\n",
                         stdout=subprocess.PIPE, check=True, text=True)
    native = [json.loads(line) for line in raw.stdout.splitlines()]
    expected = {(name, kind) for name, _, _ in products() for kind in ("f16", "bf16")}
    if {(r["case"], r["kind"]) for r in native if "case" in r} != expected:
        raise ValueError("incomplete native arithmetic results")
    print(json.dumps({"device": device, "native": native, **gemms()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
