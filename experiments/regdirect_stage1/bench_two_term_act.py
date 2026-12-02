"""Measure the opt-in residual on balanced GLM-5.3 routes with synthetic R3/R4 weights."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from bench_stage1 import (EXPERTS, SHAPES, SWIGLU_LIMIT, TOP_K, RegDirect, balanced_routing,
                          graph_of, time_graph)
from fragment_synth import reference_decode
from tessera.regdirect_binding import RegDirectClassKernel
from tessera.routed_fused import _routing_tables
from tessera.serving.native_ops import require_native_fp8_quant

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from routed_census import Sampler, timed


def oracle(arm, x, route_weight):
    """Decode each active expert independently and apply the served BF16 boundaries."""
    # Balanced routing visits one expert per route, in flat order, for M <= 16.
    out = []
    for e, w in enumerate(route_weight):
        weights = reference_decode(arm.st, e).view(torch.float8_e4m3fn).double()
        row = e // TOP_K if arm.mode == 0 else e
        z = (weights @ x[row].double()) * arm.stack.wscale[e]
        if arm.mode == 0:
            gate, up = z.bfloat16().double()
            gate = gate.clamp(max=SWIGLU_LIMIT)
            y = gate * gate.sigmoid() * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        else:
            y = z[0] * w
        out.append(y.bfloat16())
    return torch.stack(out)


def measure(graph, sampler, flush):
    cold = time_graph(graph, warmup=2, iters=15, flush=flush)
    # NVML reports board power over a longer interval than a single launch.
    warm_end = time.monotonic() + 1.1
    while time.monotonic() < warm_end:
        timed(graph.replay, 64)
    sampler.mark()
    batches = []
    stop = time.monotonic() + 1.2
    while time.monotonic() < stop:
        batches.append(timed(graph.replay, 64))
    power = sampler.since_mark()
    if not power.get("samples"):
        raise RuntimeError(f"missing NVML power samples ({sampler.source})")
    return dict(cold_us=1000 * statistics.median(cold), warm_us=1000 * statistics.median(batches),
                batches=len(batches), **power)


@torch.inference_mode()
def run(path):
    require_native_fp8_quant("register-direct activation benchmark")
    dev = torch.device("cuda", 0)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    gen = torch.Generator(device=dev).manual_seed(20261201)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    sampler = Sampler()
    sampler.start()
    ms = (1, 2, 4, 8, 16)
    receipt = dict(device=torch.cuda.get_device_name(dev), torch=torch.__version__, seed=20261201,
                   experts=EXPERTS, top_k=TOP_K, profile="R896", rows=[])
    for mode, (n, k) in SHAPES.items():
        arm = RegDirect(mode, "R896", dev, sms)
        max_rows = max(ms) * (1 if mode == 0 else TOP_K)
        x = torch.randn(max_rows, k, device=dev, generator=gen).bfloat16()
        rw = torch.rand(max(ms) * TOP_K, device=dev, generator=gen)
        ref = oracle(arm, x, rw)
        for m in ms:
            routes = m * TOP_K
            xb = x[:m if mode == 0 else routes]
            out = torch.empty(routes, n, dtype=torch.bfloat16, device=dev)
            record = dict(mode=mode, M=m, parts={}, error={}, timings=[])
            graphs, operands, routings = {}, {}, []
            for enabled in (False, True):
                kernel = RegDirectClassKernel(EXPERTS, TOP_K, dev, two_term_act=enabled)
                geom = kernel.geometry(mode, m, arm.stack.planes())
                routing = _routing_tables(balanced_routing(m, dev), rw[:routes].view(m, TOP_K), EXPERTS, dev,
                                          (geom.superblock,))
                routings.append(routing)
                items = routing.superblocks(geom.superblock)
                payload = arm.stack.planes()
                record["parts"][str(enabled)] = geom.k_parts
                def prepare():
                    return kernel.prepare_input(xb, None, len(xb), "e4m3", dev)
                def execute(args):
                    kernel.launch(mode, *args, index=0, start=0, end=EXPERTS, prefix=items, counter=None,
                                  routing=routing, parameters={"regdirect": {mode: payload}}, bm=geom.superblock,
                                  work_units=geom.units_per_item, empty_scale=None, a_row_mode=int(mode == 2),
                                  mul_weight=mode == 2, limit=SWIGLU_LIMIT, out=out)
                operands[enabled] = prepare()
                execute(operands[enabled])
                reference = ref[:routes].double()
                record["error"][str(enabled)] = float((out.double() - reference).norm() / reference.norm())
                graphs[enabled, "prepare"] = graph_of(prepare)
                graphs[enabled, "kernel"] = graph_of(lambda: execute(operands[enabled]))
                graphs[enabled, "combined"] = graph_of(lambda: execute(prepare()))
            for direction, keys in (("forward", list(graphs)), ("reverse", list(reversed(graphs)))):
                for enabled, scope in keys:
                    record["timings"].append(dict(direction=direction, two_term=enabled, scope=scope,
                                                  **measure(graphs[enabled, scope], sampler, flush)))
            receipt["rows"].append(record)
            path.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"mode={mode} M={m} parts={record['parts']} relative errors={record['error']}", flush=True)
            del graphs, operands
    sampler.stop_flag = True
    sampler.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
