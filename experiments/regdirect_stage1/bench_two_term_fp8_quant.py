"""Measure padded activation preparation and the one-token routed projection on GB10."""
import argparse
from functools import partial
import json
from pathlib import Path

import torch

from bench_stage1 import EXPERTS, SHAPES, SWIGLU_LIMIT, TOP_K, RegDirect, balanced_routing, graph_of
from bench_two_term_act import Sampler, measure
from tessera.regdirect_binding import RegDirectClassKernel
from tessera.routed_fused import _routing_tables
from tessera.serving.native_ops import require_native_fp8_quant
from tessera.two_term_fp8 import quantize_e4m3_two_term
from tessera.two_term_fp8_cuda import quantize_e4m3_two_term_cuda, quantize_e4m3_two_term_packed


def eager_prepare(x):
    """Use the eager packing from c486e994, including the two sentinel copies."""
    hi, sh, lo, sl = quantize_e4m3_two_term(x)
    codes = hi.new_zeros((2, len(x) + 1, x.shape[1]))
    codes[0, :-1].copy_(hi)
    codes[1, :-1].copy_(lo)
    return codes, torch.stack((sh, sl))


def projection_graphs(mode, x, arm, prepare):
    """Capture prepare + kernel at one token with the same R896 weights in all arms."""
    dev = x.device
    stack = RegDirect(mode, "R896", dev, arm.sms).stack
    n, _ = SHAPES[mode]
    ids = balanced_routing(1, dev)
    rw = torch.full((1, TOP_K), 1 / TOP_K, device=dev)
    out = torch.empty(TOP_K, n, dtype=torch.bfloat16, device=dev)
    graphs, operands = {}, {}
    launches = []
    for name, pack in prepare.items():
        kernel = arm if name == "native" else RegDirectClassKernel(EXPERTS, TOP_K, dev, two_term_act=True)
        geom = kernel.geometry(mode, 1, stack.planes())
        routing = _routing_tables(ids, rw, EXPERTS, dev, (geom.superblock,))
        args = dict(index=0, start=0, end=EXPERTS, prefix=routing.superblocks(geom.superblock), counter=None,
                    routing=routing, parameters={"regdirect": {mode: stack.planes()}}, bm=geom.superblock,
                    work_units=geom.units_per_item, empty_scale=None, a_row_mode=int(mode == 2),
                    mul_weight=mode == 2, limit=SWIGLU_LIMIT, out=out)
        launches.append(args)
        if name == "fused":
            pack = partial(quantize_e4m3_two_term_packed, x, pad_zero_row=True)
        else:
            operands[name] = pack()
            graphs[name, "kernel"] = graph_of(partial(kernel.launch, mode, *operands[name], **args))
        graphs[name, "combined"] = graph_of(lambda: kernel.launch(mode, *pack(), **args))
        if name == "eager":
            graphs[name, "combined"].replay()
            reference = out.clone()
        elif name == "fused":
            graphs[name, "combined"].replay()
            assert torch.equal(out, reference)
    # CUDA graphs retain addresses. Keep all externally allocated tensors alive through replay.
    return graphs, (launches, operands)


@torch.inference_mode()
def run(path):
    require_native_fp8_quant("fused two-term activation benchmark")
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(20261201)
    flush = torch.ones(64 << 20, device=dev)
    arm = RegDirectClassKernel(EXPERTS, TOP_K, dev, two_term_act=False)
    sampler = Sampler()
    sampler.start()
    receipt = dict(device=torch.cuda.get_device_name(dev), torch=torch.__version__,
                   seed=gen.initial_seed(), power_source=sampler.source, measurements=[])
    try:
        for mode, (_, k) in SHAPES.items():
            for m in (1, 2, 4, 8, 16, 64, 256):
                x = torch.randn(m, k, generator=gen, device=dev).bfloat16()
                prepare = dict(native=partial(arm.prepare_input, x, None, m, "e4m3", dev),
                               eager=partial(eager_prepare, x),
                               fused=partial(quantize_e4m3_two_term_cuda, x, pad_zero_row=True))
                graphs = {(name, "prepare"): graph_of(fn) for name, fn in prepare.items()}
                # A down projection processes one activation per route, eight per token.
                if m == (1 if mode == 0 else TOP_K):
                    projections, keepalive = projection_graphs(mode, x, arm, prepare)
                    graphs.update(projections)
                for order, keys in (("forward", graphs), ("reverse", reversed(graphs))):
                    for name, scope in keys:
                        receipt["measurements"].append(dict(rows=m, k=k, arm=name, scope=scope, order=order,
                                                            **measure(graphs[name, scope], sampler, flush)))
                path.write_text(json.dumps(receipt, indent=2) + "\n")
                print(f"K={k} rows={m}", flush=True)
                if ("native", "combined") in graphs:
                    del projections, keepalive
                del graphs
    finally:
        sampler.stop_flag = True
        sampler.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
