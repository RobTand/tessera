"""Measure standalone RDNA kernels with HIP events and the selected board's power sensor."""
import argparse
import ctypes
from ctypes.util import find_library
from dataclasses import replace
from functools import partial
from hashlib import sha256
import importlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import time

WARMUPS = 16
PAIRS = 64
WINDOW_BITS = 12
QUANT = ("fp8_per_token_dynamic", "e2m1_group16_ue4m3_static")
PROJECT = ("rdna_regdirect", "rdna_window", "rdna_regdirect_a4", "rdna_regdirect_bf16")


def sensor(device):
    """Resolve HIP's visible device ordinal to its PCI device and board sensor."""
    hip = ctypes.CDLL(find_library("amdhip64") or "libamdhip64.so")
    buf = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(buf, len(buf), device) != 0:
        raise RuntimeError(f"HIP could not resolve the PCI address of device {device}")
    pci = buf.value.decode().lower()
    files = [p for p in Path("/sys/class/hwmon").glob("hwmon*/power1_average")
             if (p.parent / "device").resolve().name == pci and (p.parent / "name").read_text().strip() == "amdgpu"]
    if len(files) != 1:
        raise RuntimeError(f"expected one amdgpu power1_average for {pci}, found {files}")
    return files[0]


def memory(torch, limit):
    live, peak = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
    if max(live, peak) > limit:
        raise MemoryError(f"live={live} peak={peak} exceeds the {limit}-byte limit")
    return peak


def power_window(call, sync, watts, seconds, clock=time.monotonic):
    """Integrate board power while counting completed calls in the same time window."""
    previous = watts()
    start = last = clock()
    joules, calls, samples = 0., 0, 1
    while last - start < seconds:
        for _ in range(PAIRS):
            call()
        sync()
        calls += PAIRS
        if clock() - last >= .05:
            current = watts()
            end = clock()
            if min(previous, current) <= 0 or not math.isfinite(previous + current):
                raise ValueError("power1_average must report positive finite power")
            joules += (end - last) * (previous + current) * .5
            previous, last = current, end
            samples += 1
    return dict(seconds=last-start, calls=calls, samples=samples, joules=joules, mean_watts=joules/(last-start))


def a4_unit(torch, rep, index, rng):
    from tessera.compact_prep import WindowLutUnit

    n, k = 2 * rep.rows, rep.cols
    scales = torch.randint(256, (rep.rows * (k // 16),), dtype=torch.uint8, generator=rng)
    return WindowLutUnit(rep, index, scales, torch.arange(0x30, 0x40, dtype=torch.uint8),
                         1., WINDOW_BITS, n, k, 2, 16, torch.zeros(k, dtype=torch.int32), 0)


def workload(torch, name, m, k, n):
    from tessera import rdna_quant as quant

    rng = torch.Generator().manual_seed(1873)
    x = torch.randn(m, k, generator=rng, dtype=torch.bfloat16).cuda()
    if name in QUANT:
        if name == QUANT[0]:
            return partial(quant.fp8_per_token_dynamic, x), x.nbytes + m*k + 4*m, None
        return partial(quant.e2m1_group16_ue4m3_static, x, 1.), x.nbytes + m*k//2 + m*k//16, None

    if name == "rdna_regdirect":
        from tessera import rdna_regdirect as module
    else:
        module = importlib.import_module("tessera." + name)
    rates = (4,) * k
    pair = name == "rdna_regdirect_a4"
    codes = torch.randint(16, (n//2 if pair else n, k), dtype=torch.uint8, generator=rng)
    nstates = 1 << WINDOW_BITS
    weights = torch.linspace(.5, 1., n)
    if name == "rdna_regdirect_bf16":
        inputs = (x,)
    elif pair:
        inputs = quant.e2m1_group16_ue4m3_static(x, 1.)
    else:
        inputs = quant.fp8_per_token_dynamic(x)
    palette = torch.linspace(-4., 4., 256).to(torch.float8_e4m3fn).view(torch.uint8)
    index = torch.randint(256, (nstates,), dtype=torch.uint8, generator=rng)
    table = palette[index.long()]
    if name == "rdna_regdirect":
        from tessera.rdna_fragment_wire import repack_codes

        wire = repack_codes(codes, rates, projection_group="down", window_bits=WINDOW_BITS).to("cuda")
        w, tab = weights.cuda().view(1, 1, n), table.cuda()
        fn = partial(module.forward, wire, tab, w, *inputs)
        weight_bytes = wire.residency_bytes() + w.nbytes + tab.nbytes
    else:
        from tessera.kernel_window_gemv import Plan, WindowGemvUnit, repack_window_body

        rep = repack_window_body(codes, rates)
        if pair:
            unit = a4_unit(torch, rep, index, rng)
            wire = module.repack_a4_unit(unit, device="cuda")
            fn = partial(module.dense, wire, *inputs)
        elif name == "rdna_window":
            rep = replace(rep, words=rep.words.cuda(), perm=rep.perm.cuda(), runs=rep.runs.cuda())
            unit = WindowGemvUnit(rep, table.view(torch.float8_e4m3fn).bfloat16().cuda(), weights.cuda(),
                                  WINDOW_BITS, Plan(), codes_of_state=index.cuda(), native=palette.cuda())
            wire = module.prepare_window(unit, table=table.cuda())
            fn = partial(module.dense, inputs[0], wire, a_scale=inputs[1])
        else:
            unit = WindowGemvUnit(rep, table.view(torch.float8_e4m3fn).bfloat16(), weights, WINDOW_BITS,
                                  Plan(), family="value")
            wire = module.repack_bf16_unit(unit, device="cuda")
            fn = partial(module.dense, x, wire)
        weight_bytes = module.prepared_bytes(wire)
    return fn, weight_bytes + sum(t.nbytes for t in inputs) + 2*m*n, 2*m*n*k


def measure(torch, name, m, k, n, limit, watts, seconds):
    torch.cuda.reset_peak_memory_stats()
    # Refuse oversized shapes before constructing the CPU fixtures or copying inputs.
    minimum = 2*m*k + (0 if name in QUANT else n*k//(4 if name == "rdna_regdirect_a4" else 2))
    if torch.cuda.memory_allocated() + minimum > limit:
        raise MemoryError(f"{name} M={m} K={k} needs at least {minimum} bytes")
    call, size, flops = workload(torch, name, m, k, n)
    for _ in range(WARMUPS):
        call()
    torch.cuda.synchronize()
    memory(torch, limit)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(PAIRS)]
    for begin, end in events:
        begin.record()
        call()
        end.record()
    torch.cuda.synchronize()
    us = [a.elapsed_time(b) * 1000 for a, b in events]
    window = power_window(call, torch.cuda.synchronize, watts, seconds)
    work_per_j = window["calls"] / (1e9 * window["joules"])
    return dict(kernel=name, m=m, k=k, n=None if name in QUANT else n, logical_bytes=size,
                flops=flops, event_us=us, median_us=median(us), board=window,
                gb_per_j=size * work_per_j, gflop_per_j=None if flops is None else flops * work_per_j,
                peak_allocated_bytes=memory(torch, limit))


def markdown(report):
    lines = [f"# RDNA benchmark on {report['device']} ({report['arch']})", "",
             f"Board sensor `{report['sensor']}`. GPU allocator limit {report['limit_bytes']} bytes.",
             "GB counts logical input, output, and resident weight bytes once per call.",
             "Projection FLOPs count two operations per multiply-add.", "",
             "| Kernel | M | K | N | Median µs | Board W | GB/J | GFLOP/J | Peak MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["rows"]:
        gf = "—" if r["gflop_per_j"] is None else f"{r['gflop_per_j']:.3f}"
        lines.append(f"| {r['kernel']} | {r['m']} | {r['k']} | {r['n'] or '—'} | {r['median_us']:.2f} | "
                     f"{r['board']['mean_watts']:.2f} | {r['gb_per_j']:.3f} | {gf} | {r['peak_allocated_bytes']/2**20:.2f} |")
    if report["unavailable"]:
        lines.extend(["", "Unavailable modules: " + ", ".join(report["unavailable"])])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("quant", *PROJECT), nargs="+", default=["quant", *PROJECT])
    parser.add_argument("--m", nargs="+", type=int, default=[1, 4, 16, 64, 128])
    parser.add_argument("--k", nargs="+", type=int, default=[1024, 2048, 4096, 8192])
    parser.add_argument("--n", type=int, default=512, help="projection output columns")
    parser.add_argument("--max-live-mib", type=float, default=60.)
    parser.add_argument("--power-seconds", type=float, default=2.)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.max_live_mib < 64:
        parser.error("--max-live-mib must be positive and less than 64")
    if not math.isfinite(args.power_seconds) or args.power_seconds < 2.:
        parser.error("--power-seconds must be finite and at least 2")
    if min(args.m + args.k) < 1 or any(k % 16 for k in args.k) or args.n < 1 or args.n % 4:
        parser.error("require positive M, K divisible by 16, and N divisible by 4")
    if args.json_out.resolve() == args.markdown_out.resolve():
        parser.error("use distinct JSON and Markdown paths")

    import torch
    from tessera import rdna_quant

    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("requires a ROCm device")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    if arch not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        parser.error(f"unsupported RDNA benchmark target {arch}")
    limit = int(args.max_live_mib * 2**20)
    torch.cuda.set_per_process_memory_fraction(limit / props.total_memory, device)
    path = sensor(device)
    names = [*QUANT] if "quant" in args.only else []
    missing = []
    for backend in PROJECT:
        if backend in args.only:
            if backend == "rdna_regdirect" or importlib.util.find_spec("tessera." + backend) is not None:
                names.append(backend)
            else:
                missing.append(backend)
    if not names:
        parser.error("no selected backend is installed")
    quant_header = Path(rdna_quant.__file__).parent / "serving/csrc/rdna_quant.cuh"
    report = dict(schema="tessera.rdna-benchmark.v1", device=props.name, arch=arch, torch=str(torch.__version__),
                  hip=torch.version.hip, limit_bytes=limit, sensor=str(path), warmups=WARMUPS, event_pairs=PAIRS,
                  power_seconds=args.power_seconds, quant_header_sha256=sha256(quant_header.read_bytes()).hexdigest(),
                  unavailable=missing, rows=[])
    with torch.inference_mode():
        for name in names:
            for k in args.k:
                for m in args.m:
                    report["rows"].append(measure(torch, name, m, k, args.n, limit,
                                                  lambda: int(path.read_text()) / 1e6, args.power_seconds))
    args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    args.markdown_out.write_text(markdown(report))


if __name__ == "__main__":
    main()
