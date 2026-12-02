"""Measure expert projection error, CUDA graph latency and NVML energy on one GB10."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch
from safetensors import safe_open

from tessera.multi_term_nvfp4 import (
    dequantize_nvfp4_weight, nvfp4_multi_term_gemm, nvfp4_multi_term_oracle, packed_terms,
    quantize_nvfp4_multi_term_cuda, round_fp64_to_bf16,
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
            ceiling = round_fp64_to_bf16(inputs.double() @ decoded.T).double()
            scale8 = inputs.float().abs().amax(-1, keepdim=True) / 448
            fp8 = (inputs / torch.where(scale8 == 0, 1., scale8)).clamp(-448, 448).to(torch.float8_e4m3fn)
            predictions = {"W4A16": ceiling, "W4A8": round_fp64_to_bf16((fp8.double()*scale8) @ decoded.T)}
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


def routed_inputs(model, capture, n, k, experts, record):
    config = json.loads((model / "config.json").read_text())["text_config"]
    if (config["n_group"], config["topk_method"], config["scoring_func"],
            config["num_experts_per_tok"]) != (1, "noaux_tc", "sigmoid", experts):
        raise ValueError("the benchmark needs the single-group sigmoid top-k router")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model.layers.5.mlp"
    def tensor(name):
        key = f"{prefix}.{name}"
        with safe_open(model / index[key], framework="pt") as handle:
            return handle.get_tensor(key).cuda()

    file = capture / (prefix.replace(".", "__") + "__experts.pt")
    captured = torch.load(file, map_location="cpu", weights_only=True)["inputs"]
    x = captured[-1:].cuda().bfloat16()
    logits = x.float() @ tensor("gate.weight").float().T
    scores = logits.sigmoid() + tensor("gate.e_score_correction_bias")
    active = scores.topk(experts).indices.flatten().tolist()
    down = (n, k) == (4096, 1024)
    weights, inputs, hashes = [], [], []
    for expert in active:
        base = f"experts.{expert}"
        gate = tensor(base + ".gate_proj.weight")
        if down:
            limit = config["swiglu_limit"]
            gate_x = (x @ gate.T).float().clamp(max=limit)
            up_x = (x @ tensor(base + ".up_proj.weight").T).float().clamp(-limit, limit)
            inputs.append((torch.nn.functional.silu(gate_x)*up_x).bfloat16()[:, :k])
            w = tensor(base + ".down_proj.weight")[:, :k].contiguous()
        else:
            inputs.append(x)
            w = gate
        if w.shape != (n, k):
            raise ValueError(f"expert {expert} has weight shape {w.shape}, expected {(n, k)}")
        weights.append(stock_planes(w, 2688/w.float().abs().max()))
        hashes.append(digest(w))
    inputs = torch.cat(inputs)
    record.update(layer=5, checkpoint_experts=config["n_routed_experts"], active_experts=active,
                  capture=file.name, capture_row=len(captured)-1, input_sha256=digest(inputs), weight_sha256=hashes)
    return tuple(torch.stack(parts) for parts in zip(*weights)), inputs


def packed_units(codes, scales):
    """Return exact signed integers in units of 2^-10 for group-16 NVFP4."""
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten().long()
    levels = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.int64)
    exp, mantissa = scales.long() >> 3, scales.long() & 7
    units = torch.where(exp == 0, mantissa, (8+mantissa) << (exp-1).clamp_min(0))
    return levels[nibbles & 7] * torch.where(nibbles < 8, 1, -1) * units.repeat_interleave(16)


def routed_oracle(packed, weight):
    actual = nvfp4_multi_term_gemm(packed, weight).cpu()
    gpu_reference = nvfp4_multi_term_oracle(packed, weight)
    gpu_rounded = round_fp64_to_bf16(gpu_reference).cpu()
    gpu_cast = gpu_reference.bfloat16().cpu()
    gpu_fp64 = gpu_reference.cpu()
    cpu_packed = tuple(p.cpu() for p in packed)
    cpu_weight = tuple(p.cpu() for p in weight)
    cpu_fp64 = nvfp4_multi_term_oracle(cpu_packed, cpu_weight)
    def ordered(t):
        bits = t.view(torch.int16).int()
        return torch.where(bits < 0, -32768-bits, bits)
    gpu_ulps = (ordered(actual)-ordered(gpu_rounded)).abs()
    cpu_ulps = (ordered(actual)-ordered(round_fp64_to_bf16(cpu_fp64))).abs()
    mismatches = ((gpu_ulps != 0) | (cpu_ulps != 0)).nonzero().tolist()
    cancellations = []
    q, sf, a = cpu_packed
    wq, ws, wg = cpu_weight
    for expert, row, col in mismatches:
        w = packed_units(wq[expert, col], ws[expert, col])
        dots = [int((packed_units(q[t, expert], sf[t, expert])*w).sum()) for t in range(len(q))]
        total = sum(Fraction(dot, 1 << 20) / Fraction(a[t, expert].item()) for t, dot in enumerate(dots))
        if total * Fraction(wg[expert].item()) == 0 and actual[expert, row, col] == 0:
            cancellations.append(dict(expert=expert, col=col, dots=dots,
                                      cpu_fp64=cpu_fp64[expert, row, col].item(),
                                      gpu_fp64=gpu_fp64[expert, row, col].item()))
    return dict(count=actual.numel(), nonzero=actual.count_nonzero().item(),
                torch_gpu_cast_different=(actual != gpu_cast).count_nonzero().item(),
                torch_cpu_cast_different=(actual != cpu_fp64.bfloat16()).count_nonzero().item(),
                different=gpu_ulps.count_nonzero().item(), max_bf16_ulp=gpu_ulps.max().item(),
                cpu_different=cpu_ulps.count_nonzero().item(), cpu_max_bf16_ulp=cpu_ulps.max().item(),
                cancellations=cancellations, accepted_different=len(mismatches)-len(cancellations))


def timing(n, k, record, save, experts=1, model=MODEL, capture=CAPTURE):
    gen = torch.Generator(device="cuda").manual_seed(20261201)
    if experts == 1:
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
        weight = stock_planes(w, 2688 / w.float().abs().max())
        inputs = torch.randn((8, k), generator=gen, device="cuda", dtype=torch.bfloat16)
    else:
        weight, inputs = routed_inputs(model, capture, n, k, experts, record)
        record["oracle"] = []
        for terms in range(1, 5):
            packed = quantize_nvfp4_multi_term_cuda(inputs, terms)
            record["oracle"].append(dict(terms=terms, **routed_oracle(packed, weight)))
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
        timing(n, k, record, save, args.experts, args.model, args.capture)
    else:
        record["accuracy"] = accuracy(args.model, args.capture)
    save()


if __name__ == "__main__":
    main()
