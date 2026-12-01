"""Measure both dense projections with synthetic mixed-rate fragment weights on one RTX 3080."""
import argparse
import ctypes
import ctypes.util
import json
from pathlib import Path
import statistics
import time

import torch

from experiments.regdirect_stage1.fragment_synth import make_stack
from tessera import sm86_regdirect as rd
from tessera.regdirect_routed import with_zero_row


def elapsed(call, *, before=None, repeats=21):
    samples = []
    for _ in range(repeats):
        if before:
            before()
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        call()
        b.record()
        samples.append((a, b))
    torch.cuda.synchronize()
    return [a.elapsed_time(b) * 1000 for a, b in samples]


class Power:
    def __init__(self):
        self.lib = ctypes.CDLL(ctypes.util.find_library("nvidia-ml") or "libnvidia-ml.so.1")
        self.check(self.lib.nvmlInit_v2())
        self.handle = ctypes.c_void_p()
        dev = torch.cuda.get_device_properties(0)
        self.check(self.lib.nvmlDeviceGetHandleByUUID(f"GPU-{dev.uuid}".encode(), ctypes.byref(self.handle)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML returned {code}")

    def watts(self):
        mw = ctypes.c_uint()
        self.check(self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(mw)))
        return mw.value / 1000


def energy(graph, power, m, us):
    # Run for longer than one NVML averaging interval. Integrate board power in wall time.
    batch = max(1, round(40000 / us))
    count = 0
    start = time.perf_counter()
    samples = [(start, power.watts())]
    while samples[-1][0] - start < 1.25:
        for _ in range(batch):
            graph.replay()
        torch.cuda.synchronize()
        count += batch
        samples.append((time.perf_counter(), power.watts()))
    joules = sum((b - a) * (p + q) / 2 for (a, p), (b, q) in zip(samples, samples[1:]))
    return dict(watts=joules / (samples[-1][0] - start), tokens_per_joule=count * m / joules,
                launches=count, seconds=samples[-1][0] - start, power_samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    prop = torch.cuda.get_device_properties(device)
    if torch.cuda.get_device_capability(device) != (8, 6):
        raise RuntimeError(f"expected sm_86, got {prop.name}")
    power = Power()
    torch.manual_seed(3080)
    nbytes = 64 << 20
    src = torch.full((nbytes,), 37, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)
    dst.copy_(src)
    torch.cuda.synchronize()
    times = elapsed(lambda: dst.copy_(src))
    copy_gbs = 2 * nbytes / (statistics.median(times) * 1000)
    data = dict(device=prop.name, sms=prop.multi_processor_count, torch=torch.__version__,
                cuda=torch.version.cuda, copy_buffer_bytes=nbytes, copy_gbs=copy_gbs,
                copy_us=times, results=[])
    weights = {}
    for mode, rows, ks in [(0, 1024, 128), (2, 4096, 16)]:
        weights[mode] = rd.prepare(**make_stack(mode, 1, rows, ks, [(3, 4, ks // 2)], 3080 + mode, device))
    cells = [(mode, m, a) for m in (1, 4, 16, 64, 256) for mode in weights for a in ("fp16", "e4m3")]
    for direction, order in [("forward", cells), ("reverse", reversed(cells))]:
        for mode, m, a_mode in order:
            weight = weights[mode]
            k = 4096 if mode == 0 else 1024
            values = torch.randint(-4, 5, (m, k), dtype=torch.int32, device=device).half()
            scale = None
            if a_mode == "e4m3":
                values = values.to(torch.float8_e4m3fn).view(torch.uint8)
                scale = torch.ones(m, device=device)
            x = with_zero_row(values)
            def project():
                return rd.forward(weight, x, a_mode=a_mode, a_scale=scale, limit=7.0)
            project()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = project()
            for _ in range(8):
                graph.replay()
            warm = elapsed(graph.replay)
            cold = elapsed(graph.replay, before=lambda: dst.copy_(src))
            logical = rd.resident_bytes(weight) + values.nbytes + out.nbytes + (0 if scale is None else scale.nbytes)
            warm_us, cold_us = statistics.median(warm), statistics.median(cold)
            result = dict(direction=direction, mode=mode, m=m, a_mode=a_mode, logical_bytes=logical,
                          warm_us=warm_us, cold_us=cold_us, warm_gbs=logical/(1000*warm_us),
                          cold_gbs=logical/(1000*cold_us), warm_samples_us=warm, cold_samples_us=cold,
                          **energy(graph, power, m, warm_us))
            data["results"].append(result)
            data["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            args.output.write_text(json.dumps(data, indent=2))
            print(direction, mode, m, a_mode, f"{warm_us:.2f}/{cold_us:.2f} us", flush=True)
            del graph, out
    power.check(power.lib.nvmlShutdown())


if __name__ == "__main__":
    main()
