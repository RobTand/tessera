"""Report launch geometry, registers, and spills for the fused window step.

Use --time on an idle GPU to compare wall time and bytes with torch.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch

from tessera import window_viterbi as wv
from tessera.encode import viterbi_window


class _Spy:
    """Wrap a ``triton.JITFunction`` so the launch's ``CompiledKernel`` is kept.

    ``jit[grid](*args)`` returns the compiled kernel in Triton 3.x, and
    ``n_regs``/``n_spills`` are populated once it has been launched.  Wrapping
    rather than reaching into a private cache means this reads exactly the
    kernel the encoder ran, at exactly the constexprs it ran it with.
    """

    def __init__(self, jit):
        self.jit = jit
        self.compiled = []

    def __getitem__(self, grid):
        inner = self.jit[grid]

        def call(*args, **kwargs):
            out = inner(*args, **kwargs)
            self.compiled.append((kwargs, out))
            return out

        return call


def compiled_step(targets, vectors, window_bits, rate):
    """Capture the step launched for these inputs, including its tile and scan."""
    wv.window_plan_cache_clear()
    kernels = wv._kernels()
    spy = _Spy(kernels.step)
    wv._CACHE["k"] = kernels._replace(step=spy)
    try:
        viterbi_window(targets, vectors, window_bits, rate, impl="fused")
    finally:
        wv._CACHE["k"] = kernels
    return spy.compiled[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="4,5,6,7,8")
    ap.add_argument("-L", "--window-bits", type=int, default=14)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--cols", type=int, default=1024)
    ap.add_argument("--time", action="store_true", help="add the wall-clock arm (quiet box only)")
    args = ap.parse_args()
    rates = [int(r) for r in args.rates.split(",")]
    L = args.window_bits

    if not torch.cuda.is_available():
        print("no CUDA device: this diagnosis reads a compiled Triton kernel")
        return 2
    dev = torch.device("cuda")
    print(f"device      : {torch.cuda.get_device_name(0)}")
    print(f"L           : {L}   rows x cols: {args.rows} x {args.cols}")
    print()

    torch.manual_seed(0)
    vectors = torch.randn(1 << L, 1, device=dev)
    targets = torch.randn(64, args.cols, device=dev)
    print("R width BL BC warps scan registers spills shared_bytes ptx_lines")
    for rate in rates:
        _, width, _ = wv._layout(dev, 1 << (L - rate), args.cols, 512)
        kw, kernel = compiled_step(targets, vectors, L, rate)
        print(rate, width, kw["BL"], kw["BC"], kw["num_warps"], kw["SCAN_UNROLL"],
              kernel.n_regs, kernel.n_spills, kernel.metadata.shared,
              len(kernel.asm["ptx"].splitlines()))

    if args.time:
        print("timing (contended boxes make this an upper bound; see principle 15)")
        t = torch.randn(args.rows, args.cols, device=dev)
        head = f"{'R':>2s} {'fused s':>10s} {'reference s':>12s} {'fused/ref':>10s} {'sse match':>10s}"
        print(head)
        print("-" * len(head))
        for rate in rates:
            out = {}
            for impl in ("fused", "reference"):
                viterbi_window(t[:64], vectors, L, rate, impl=impl)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                st, sse = viterbi_window(t, vectors, L, rate, impl=impl)
                torch.cuda.synchronize()
                out[impl] = (time.perf_counter() - t0, float(sse), st)
            same = bool(torch.equal(out["fused"][2], out["reference"][2])) and \
                out["fused"][1] == out["reference"][1]
            print(f"{rate:2d} {out['fused'][0]:10.3f} {out['reference'][0]:12.3f} "
                  f"{out['fused'][0] / out['reference'][0]:10.2f}x {str(same):>10s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
