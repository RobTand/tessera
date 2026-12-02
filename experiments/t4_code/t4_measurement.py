"""Shared encoding and measurement operations for the T4 and T8 comparisons."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[2]
ROLE_NAMES = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
ROLE_SEEDS = {"gate": 11, "up": 37, "down": 71}


def head_stamp():
    if os.environ.get("TESSERA_HEAD"):
        return os.environ["TESSERA_HEAD"]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def recipe_kwargs(recipe):
    return {"body": recipe.body, "span": recipe.span, "scale_plane": recipe.scale_plane,
            "window_bits": recipe.window_bits, "window_seed": recipe.window_seed,
            "window_sigma": recipe.window_sigma, "channel_sigma": recipe.channel_sigma}


def resolve_window_kwargs(q256, structure="dense"):
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.export import served_recipe
    from tessera.manifest import BodyKind, ScalePlaneKind

    grid = tuple_grid(E2M1_GRID, 2)
    recipe = served_recipe(grid, q256, structure)
    if (recipe.body != BodyKind.WINDOW or recipe.span != 1
            or recipe.scale_plane != ScalePlaneKind.LUT or recipe.window_bits != 14):
        raise ValueError("integrated served_recipe does not supply WINDOW span 1 LUT L14")
    return dict(grid=grid, q256=q256, **recipe_kwargs(recipe)), "served-recipe"


def encode_artifact_bytes(weight, **kwargs):
    from tessera.export import encode_linear

    try:
        return bytes(encode_linear(weight, **kwargs).blob)
    finally:
        if weight.is_cuda:
            import torch
            from tessera.window_viterbi import window_plan_cache_clear

            window_plan_cache_clear()
            torch.cuda.empty_cache()


def encode_bytes(weight, q256, kind="window", structure="dense"):
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.export import TCQ_RECIPE
    from tessera.manifest import BodyKind, ScalePlaneKind

    if kind == "window":
        kwargs, source = resolve_window_kwargs(q256, structure)
    elif kind == "research-window":
        kwargs = dict(grid=tuple_grid(E2M1_GRID, 2), q256=q256, body=BodyKind.WINDOW,
                      span=1, scale_plane=ScalePlaneKind.LUT, window_bits=14)
        source = "explicit-research-fixture-not-serving"
    elif kind == "tcq":
        kwargs = dict(grid=tuple_grid(E2M1_GRID, 2), q256=q256, **recipe_kwargs(TCQ_RECIPE))
        source = "explicit-TCQ-span2-screen-not-serving"
    else:
        raise ValueError(f"unknown encoding {kind}")
    return encode_artifact_bytes(weight, **kwargs), source


def synthetic(rows, cols, seed, device):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(rows, cols, generator=generator) * .02).to(device)


def routing(m, experts, top_k, seed, device):
    import torch

    generator = torch.Generator().manual_seed(seed)
    # Balanced round robin before shuffle, including repeated experts in a token
    # if top_k exceeds the fixture expert count; partial/empty tiles occur at M1.
    ids = (torch.arange(m * top_k) % experts)[torch.randperm(m * top_k, generator=generator)]
    weights = torch.rand(m * top_k, generator=generator).float() + .25
    return ids.reshape(m, top_k).to(device), weights.reshape(m, top_k).to(device)


def dense_scheme(blob, rows, cols, q256, name="weight"):
    return dict(family="TESSERA_NVFP4", structure="dense", grid="E2M1x2", body="WINDOW",
                plane="LUT", span=1, q256=q256, rows=rows, columns=cols,
                wire_bytes=len(blob), roles=[[name, rows]])


def routed_scheme(frames, hidden, inter, experts, q256):
    return dict(family="TESSERA_NVFP4", structure="routed_moe", grid="E2M1x2",
                body="WINDOW", plane="LUT", span=1, experts=experts,
                expert_ids=list(range(experts)),
                expert_classes=[{"start": 0, "end": experts,
                                 "q256": {"w13": [q256, q256], "w2": [q256]}}],
                groups={"w13": dict(rows=2 * inter, columns=hidden, q256=q256,
                                    wire_stride=max(len(b) for r in ("gate", "up") for b in frames[r]),
                                    roles=[["gate_proj", inter], ["up_proj", inter]]),
                        "w2": dict(rows=hidden, columns=inter, q256=q256,
                                   wire_stride=max(map(len, frames["down"])),
                                   roles=[["down_proj", hidden]])})


def dense_frame(blob, rows):
    from tessera.fused_frame import pack_fused
    return pack_fused([("weight", rows, blob)])


def make_moe_config(hidden, inter, experts, top_k, tp_size, tp_rank):
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig

    parallel = FusedMoEParallelConfig(tp_size=tp_size, pcp_size=1, dp_size=1, ep_size=1,
        tp_rank=tp_rank, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1, use_ep=False,
        all2all_backend="allgather_reducescatter", enable_eplb=False)
    return FusedMoEConfig(num_experts=experts, experts_per_token=top_k, hidden_dim=hidden,
        intermediate_size=inter, num_local_experts=experts, num_logical_experts=experts,
        activation=MoEActivation.SILU, device=torch.device("cuda"), routing_method="topk",
        moe_parallel_config=parallel, in_dtype=torch.bfloat16,
        intermediate_size_per_partition=inter // tp_size)


def capture_callable(fn):
    import torch

    eager = fn().clone()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    torch.cuda.synchronize()
    equal = bool(torch.equal(eager.view(torch.int16), output.view(torch.int16)))
    return eager, graph, output, equal


def time_callable(fn, warmup, iters):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
    # Acquisition order is authoritative. Sorting is only the median helper's
    # internal operation and never rewrites the raw event stream.
    return dict(samples_ms=samples, median_ms=statistics.median(samples), min_ms=min(samples))


def storage_bytes(named):
    from tessera.serving.residency import resident_storage_bytes

    return resident_storage_bytes(named)


def source_stamp(args):
    paths = [ROOT / "src/tessera/serving/nvfp4_route.py",
             ROOT / "src/tessera/serving/nvfp4_moe_route.py",
             ROOT / "src/tessera/serving/csrc/routed_fused_window.cu"]
    return dict(head=head_stamp(), files={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths}, flux_job_id=os.environ.get("FLUX_JOB_ID"),
                image=os.environ.get("ORACLE_IMAGE"), host=os.environ.get("HOST_NAME"), args=vars(args))


def rank_cases(args):
    return [(1, 0)] + ([(2, 0), (2, 1)] if args.tp_cuts else [])


def dense_axes(args, shape, size):
    # A replicated fixture is explicit. Its layer still carries its actual
    # world size. Output height never selects a sharding policy.
    del shape
    return list(args.dense_shard_axes) if size > 1 else ["replicated"]


def tensor_digest(tensor):
    import torch

    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def save_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n")
