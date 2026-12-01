"""Run the same routed register-direct kernels in both arm orders."""
import ctypes as C
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import pynvml
import torch

from formats import npk_bytes
from tessera.fragment_wire import _lane_words
from tessera.regdirect_routed import k_parts, route_tiles

OUT = Path(os.environ["OUT"])
POINTERS = ("wire expert_word0 hist expert_hist0 rate kperm table wscale x a_scale offsets "
            "sorted rw item_off out part arrive dump zeros").split()
INTS = "e0 e1 E Kx N KS NT top_k P out_stride a_row_mode mul_weight l2_hint xzero".split()
ARMS = ["lut14_smem", "proc_npk_alu"]


class Params(C.Structure):
    _fields_ = ([(k, C.c_void_p) for k in POINTERS] + [(k, C.c_int) for k in INTS]
                + [("limit", C.c_float)])


def check(rc):
    if rc:
        raise RuntimeError(torch.cuda.cudart().cudaGetErrorString(rc))


class Bench:
    def __init__(self, rate, proc, mode, m, *, control_rt=None):
        from tessera.alphabet import E4M3_GRID
        from tessera.encode import window_table
        from tessera.scale_channel import default_channel_sigma
        self.lib = C.CDLL(str(Path(f"r{rate}p{proc}.so").resolve()))
        self.lib.launch.argtypes = [C.POINTER(Params), C.c_int, C.c_int, C.POINTER(C.c_int), C.c_int]
        assert self.lib.params_size() == C.sizeof(Params)
        self.mode = mode
        control = control_rt is not None
        e, top = (1, 1) if control else (288, 8)
        n, k = (256, 64) if control else ((1024, 4096) if mode == 0 else (4096, 1024))
        nt, ng = (2, 1) if mode == 0 else (1, 2)
        ks = k // (32 * ng)
        self.rt = control_rt or route_tiles(m, top, e)
        sb = 8 * self.rt
        L = 16 if proc else 14
        past = (L + rate - 1) // (2 * rate)
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.info = (C.c_int * 6)(0, 0, 0, 0, 0, sms)
        self.p = Params(e0=0, e1=e, E=e, Kx=k, N=n, KS=ks, NT=n//128, top_k=top,
                        out_stride=n, a_row_mode=int(mode == 2), mul_weight=int(mode == 2),
                        l2_hint=1, xzero=(m if mode == 0 else m*top)*k, limit=10.)
        self.launch(0)
        tiles = n // (64 if mode == 0 and self.rt == 16 else 128)
        self.p.P = 1 if self.rt > 1 or control else k_parts(min(e, m*top), tiles, self.info[0]*sms, ks)
        gen = torch.Generator().manual_seed(177)
        # One seeded, balanced route stream. Each token visits eight distinct experts.
        ids = torch.randperm(e, generator=gen)[torch.arange(m * top) % e]
        sorted_ids = torch.argsort(ids, stable=True)
        counts = torch.bincount(ids, minlength=e)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
        items = torch.cat([torch.zeros(1, dtype=torch.long), ((counts + sb-1)//sb).cumsum(0)])
        wwords = nt*n*k*rate//32
        hwords = ks*4*past*rate
        xrows = self.p.xzero // k
        torch.manual_seed(232 + rate + mode)
        x = torch.randn(xrows+1, k, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
        x[-1].zero_()
        lut = window_table(E4M3_GRID, 14, sigma=default_channel_sigma(E4M3_GRID)).cuda()
        # Rotate the up table's state ordering to detect projection swaps in the control.
        tables = torch.stack([lut.roll(j) for j in range(nt)])
        self.buffers = dict(
            wire=torch.randint(-2**31, 2**31, (e*wwords,), dtype=torch.int32, device="cuda"),
            expert_word0=torch.arange(e)*wwords,
            hist=torch.zeros(e*hwords, dtype=torch.int32),
            expert_hist0=torch.arange(e)*hwords,
            rate=torch.full((e,), rate | (rate<<4) | (ks<<8), dtype=torch.int32),
            kperm=torch.arange(ks*ng, dtype=torch.int16).repeat(e),
            table=tables.repeat(e, 1, 1) if not proc else torch.empty(0, dtype=torch.uint8),
            wscale=torch.ones(e*nt*n), x=x, a_scale=torch.ones(xrows),
            offsets=offsets.int(), sorted=sorted_ids.int(), rw=torch.ones(m*top),
            item_off=items.int(), out=torch.empty(m*top, n, dtype=torch.bfloat16, device="cuda"),
            part=torch.empty(int(items[-1])*tiles*self.p.P*2*128*sb if self.p.P > 1 else 1),
            arrive=torch.zeros(int(items[-1])*tiles, dtype=torch.int32),
            zeros=torch.zeros(4096, dtype=torch.uint8),
        )
        if control:
            codes = torch.randint(1<<rate, (nt, n, k), generator=gen)
            f = (codes.reshape(2,n,ks,32).permute(2,0,1,3) if mode == 0 else
                 codes.reshape(n,ks,2,32).permute(1,2,0,3))
            fields = f.reshape(ks,2,n//128,8,8,2,4,8).permute(2,0,3,4,6,1,7,5)
            self.buffers["wire"] = _lane_words(fields.reshape(n//128,ks,8,32,32), rate).contiguous()
            self.buffers["x"][:-1] = torch.eye(k, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
            states = torch.zeros(nt, k, dtype=torch.long)
            weights = torch.empty(nt, n, k)
            table_cpu = npk_bytes().repeat(nt, 1) if proc else tables.cpu()
            for row in range(n):
                states = ((states << rate) | codes[:, row]) & ((1<<L)-1)
                weights[:, row] = table_cpu.gather(1, states).view(torch.float8_e4m3fn).float()
            if mode == 0:
                gate, up = weights
                gate = gate.clamp(max=10)
                self.expected = (gate / (1 + torch.exp(-gate)) * up.clamp(-10,10)).T.to(torch.bfloat16)
            else:
                self.expected = weights[0].T.to(torch.bfloat16)
        for name, tensor in self.buffers.items():
            self.buffers[name] = tensor.cuda().contiguous()
            setattr(self.p, name, self.buffers[name].data_ptr())
        # Logical bytes: unique active weights, history, tables, scales, X and output.
        # Index metadata, cache hits, rereads and partials are outside this metric.
        active = int((counts > 0).sum())
        self.logical = active*(4*(wwords+hwords) + (0 if proc else nt*16384) + nt*n*4)
        self.logical += xrows*k + xrows*4 + m*top*n*2
        self.macs = m*top*nt*n*k

    def launch(self, count):
        check(self.lib.launch(C.byref(self.p), self.mode, self.rt, self.info, count))

    def ms(self, count):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        self.launch(count)
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) / count


def measure(b, gpu):
    pilot = b.ms(4)
    b.ms(max(1, math.ceil(1050 / pilot)))  # clear the previous arm from the 1 s board power average
    power = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            power.append([time.monotonic(), pynvml.nvmlDeviceGetPowerUsage(gpu) / 1000])
            stop.wait(.05)

    worker = threading.Thread(target=sample)
    worker.start()
    try:
        start = time.monotonic()
        times = [b.ms(max(1, math.ceil(90/pilot))) for _ in range(3)]
        end = time.monotonic()
    finally:
        stop.set()
        worker.join()
    watts = statistics.mean(w for _, w in power)
    ms = statistics.median(times)
    return dict(ms=ms, batch_ms=times, watts=watts, power_samples=power, wall_window=[start,end],
                blocks_per_sm=b.info[0], registers=b.info[1], static_smem=b.info[2],
                dynamic_smem=b.info[3], local_bytes=b.info[4], rt=b.rt, k_parts=b.p.P,
                logical_bytes=b.logical, effective_GB_s=b.logical/ms/1e6,
                useful_MAC=b.macs, useful_GMAC_J=b.macs/(ms*watts*1e6))


def main():
    from formats import halves
    torch.set_num_threads(1)
    props = torch.cuda.get_device_properties(0)
    assert (props.major, props.minor) == (12, 1)
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    ref = npk_bytes()
    a, b = halves()
    literal = (a.float() + 2*b.float()).to(torch.float8_e4m3fn).view(torch.uint8)
    literal[literal == 128] = 0
    raw = dict(gpu=str(props), law_sha256=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
               literal_mismatches=int((literal != ref).sum()), controls=[], timings=[])
    for rate in (2, 3, 4):
        for proc in (0, 1):
            lib = C.CDLL(str(Path(f"r{rate}p{proc}.so").resolve()))
            out = torch.empty_like(ref, device="cuda")
            check(lib.parity(C.c_void_p(out.data_ptr())))
            assert torch.equal(out.cpu(), ref)
            for mode in (0,2):
                for rt in (1,8,16):
                    print("one-hot", rate,proc,mode,rt, flush=True)
                    b = Bench(rate, proc, mode, 64, control_rt=rt)
                    b.launch(1)
                    actual = b.buffers["out"].cpu()
                    if not torch.equal(actual, b.expected):
                        raise ValueError((rate,proc,mode,rt,(actual != b.expected).sum().item(),
                                          (actual.float()-b.expected).abs().max().item()))
                    raw["controls"].append([rate,proc,mode,rt,actual.numel()])
    print("All state and one-hot projection controls passed", flush=True)
    if "--controls-only" in sys.argv:
        return
    for rate in (2,3,4):
        for mode in (0,2):
            for m in (1,4,16,64,256,2048,4096):
                arms = [Bench(rate, proc, mode, m) for proc in (0,1)]
                for order, pair in enumerate(((0,1),(1,0))):
                    for proc in pair:
                        row = measure(arms[proc], gpu)
                        raw["timings"].append(dict(R=rate, M=m, mode=mode, arm=ARMS[proc], order=order, **row))
                (OUT/"bench.json").write_text(json.dumps(raw))
                print(rate, mode, m, [round(r["ms"],4) for r in raw["timings"][-4:]], flush=True)
                del arms


if __name__ == "__main__":
    main()
