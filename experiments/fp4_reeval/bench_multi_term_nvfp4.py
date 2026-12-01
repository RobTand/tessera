"""Measure expert projection error, CUDA graph latency and NVML energy on one GB10."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

from tessera.multi_term_nvfp4 import (
    dequantize_nvfp4_weight, nvfp4_multi_term_gemm, packed_terms, quantize_nvfp4_multi_term_cuda,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from routed_census import Sampler

MODEL = Path("/mnt/shared/models/GLM-5.3-Flash-BF16")
CAPTURE = Path("/mnt/shared/dq-runs/glm53-bf16-pread-capture-1469b9b-20260901/act")


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def stock_planes(w, a):
    from vllm import _custom_ops as ops

    q, sf = ops.scaled_fp4_quant(w, a.reshape(1), is_sf_swizzled_layout=False)
    return q, sf.reshape(w.shape[0], -1).view(torch.uint8), a.reciprocal()


def accuracy(model, capture):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    limit = json.loads((model / "config.json").read_text())["text_config"]["swiglu_limit"]
    results = []
    for layer in (5, 20, 42):
        prefix = f"model.language_model.layers.{layer}.mlp.experts"
        file = capture / (prefix.replace(".", "__") + ".pt")
        captured = torch.load(file, map_location="cpu", weights_only=True)["inputs"]
        x = captured[-256:].cuda().bfloat16().contiguous()
        weights, shards = {}, {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"{prefix}.0.{proj}.weight"
            shards[proj] = index[key]
            with safe_open(model / index[key], framework="pt") as handle:
                weights[proj] = handle.get_tensor(key).cuda()
        gate = (x @ weights["gate_proj"].T).float().clamp(max=limit)
        up = (x @ weights["up_proj"].T).float().clamp(-limit, limit)
        down = (torch.nn.functional.silu(gate) * up).bfloat16()
        for proj, w in weights.items():
            inputs = down if proj == "down_proj" else x
            weight = stock_planes(w, 2688 / w.float().abs().max())
            decoded = dequantize_nvfp4_weight(weight)
            bf16 = (inputs @ w.T).double()
            ceiling = (inputs.double() @ decoded.T).bfloat16().double()
            scale8 = inputs.float().abs().amax(-1, keepdim=True) / 448
            fp8 = (inputs / torch.where(scale8 == 0, 1., scale8)).clamp(-448, 448).to(torch.float8_e4m3fn)
            predictions = {"W4A16": ceiling, "W4A8": ((fp8.double()*scale8) @ decoded.T).bfloat16()}
            # Use the static input multiplier from the routed E2M1 geometry benchmark.
            static = torch.full((), 896., device=x.device)
            aq, asc, _ = stock_planes(inputs, static)
            predictions["stock"] = torch.cat([
                nvfp4_multi_term_gemm((codes[None], scales[None], static.expand(1, 4).contiguous()), weight)
                for codes, scales in zip(aq.split(4), asc.split(4))])
            # All arms see the same 256 captured rows in four-route buckets.
            for t in (1, 2, 3, 4):
                predictions[f"T{t}"] = torch.cat([
                    nvfp4_multi_term_gemm(quantize_nvfp4_multi_term_cuda(block, t), weight)
                    for block in inputs.split(4)])
            ranks = {}
            for name, y in predictions.items():
                ranks[name] = {key: [(y.double()-ref).square().sum().item(), ref.square().sum().item()]
                               for key, ref in (("total", bf16), ("activation", ceiling))}
            results.append(dict(layer=layer, projection=proj, shape=list(w.shape), shard=shards[proj],
                                weight_sha256=digest(w), activation_sha256=digest(inputs), capture=file.name,
                                capture_slice=[len(captured)-len(inputs), len(captured)], score=ranks))
    return results


def capture_graph(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def measure(call, flush, m, sampler):
    cold = flush is not None
    reps = 1 if cold else 32
    def batch():
        if cold:
            flush.sum()
        for _ in range(reps):
            call()

    batch()
    torch.cuda.synchronize()
    graph = capture_graph(batch)
    # Warm the NVML power window, then count all completed projections in the sampled wall interval.
    for prime in (True, False):
        sampler.mark()
        start = time.monotonic()
        replays = 0
        while time.monotonic() - start < 1.1:
            for _ in range(16):
                graph.replay()
            torch.cuda.synchronize()
            replays += 16
        if not prime:
            power = sampler.since_mark()
    if not power["samples"] or not power["power_w_mean"]:
        raise RuntimeError(f"no NVML power samples: {sampler.source}")
    # External event nodes exclude the cache flush from the timed operator interval.
    begin, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    def timed_batch():
        if cold:
            flush.sum()
        begin.record()
        for _ in range(reps):
            call()
        end.record()

    timer = capture_graph(timed_batch)
    durations = []
    for _ in range(21):
        timer.replay()
        end.synchronize()
        durations.append(1000 * begin.elapsed_time(end) / reps)
    return dict(us=statistics.median(durations), event_us=durations, completed=replays*reps,
                tokens_per_joule=m*replays*reps/(power["seconds"]*power["power_w_mean"]), **power)


def timing(n, k, record, save, experts=1):
    gen = torch.Generator(device="cuda").manual_seed(20261201)
    w = torch.randn((experts*n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = stock_planes(w, 2688 / w.float().abs().max())
    if experts > 1:
        q, sf, scale = weight
        weight = q.reshape(experts, n, -1), sf.reshape(experts, n, -1), scale
    inputs = torch.randn((8, k), generator=gen, device="cuda", dtype=torch.bfloat16)
    props = torch.cuda.get_device_properties(0)
    flush = torch.ones(2*props.L2_cache_size // 4, device="cuda")
    sampler = Sampler()
    sampler.start()
    record.update(seed=20261201, experts=experts, shape=[n, k], timing=[], l2_bytes=props.L2_cache_size, nvml=sampler.source)
    try:
        cells = [(m, t, scope) for m in (1, 2, 4, 8) for t in (1, 2, 3, 4)
                 for scope in ("quantize", "gemm", "combined")]
        if experts > 1:
            cells = [(1, t, "gemm") for t in (1, 2, 3, 4)]
            weight_bytes = sum(p.numel()*p.element_size() for p in weight[:2])
            source = torch.empty(weight_bytes, dtype=torch.uint8, device="cuda").fill_(1)
            dest = torch.empty_like(source)
            copy = measure(lambda: dest.copy_(source), flush, 1, sampler)
            record.update(weight_bytes=weight_bytes, copy=copy,
                          copy_read_write_gbs=2*weight_bytes/(copy["us"]*1000))
        for order in ("forward", "reverse"):
            for m, t, scope in cells if order == "forward" else reversed(cells):
                used = packed_terms(t, m)
                def quant():
                    return quantize_nvfp4_multi_term_cuda(inputs[:experts*m], used)
                packed = quant()
                calls = dict(quantize=quant, gemm=lambda: nvfp4_multi_term_gemm(packed, weight),
                             combined=lambda: nvfp4_multi_term_gemm(quant(), weight))
                for cache in ("cold", "warm"):
                    row = measure(calls[scope], flush if cache == "cold" else None, m, sampler)
                    if experts > 1:
                        row["weight_gbs"] = weight_bytes/(row["us"]*1000)
                        row["percent_copy"] = 100*row["weight_gbs"]/record["copy_read_write_gbs"]
                    record["timing"].append(dict(m=m, requested=t, used=used, scope=scope, cache=cache,
                                                 order=order, **row))
                save()
                print(order, m, t, scope, flush=True)
    finally:
        sampler.stop_flag = True
        sampler.join()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--shape", choices=("2048x4096", "4096x1024"))
    p.add_argument("--experts", type=int, choices=(1, 8), default=1)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--capture", type=Path, default=CAPTURE)
    args = p.parse_args()
    record = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
        tmp.replace(args.output)
    if args.shape:
        n, k = map(int, args.shape.split("x"))
        timing(n, k, record, save, args.experts)
    else:
        record["accuracy"] = accuracy(args.model, args.capture)
    save()


if __name__ == "__main__":
    main()
