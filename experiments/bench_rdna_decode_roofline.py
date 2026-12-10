"""Cold-cache decode roofline for the four RDNA projection lanes of bench_rdna_suite.

A decode step streams every layer's weights once, so the cache does not hold them. Each cold row
replays one HIP graph that calls every one of several distinct device copies of one prepared weight,
and the copies together exceed --cold-mib (default four times the 64 MiB gfx1201 L3). A hot row
replays one copy 32 times for contrast. All copies must give bit-identical outputs, and no weight
storage of a copy may belong to an earlier copy. The JSON holds
the median microseconds per call, weight GB/s, board watts and GFLOP/J of each row, and a 1 GiB
device copy as the stream ceiling.
"""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
SHAPES = ("2048x2048", "6144x2048", "2048x6144", "4096x2048")  # rows (N) x K
LANES = ("rdna_regdirect", "rdna_regdirect_bf16", "rdna_regdirect_a4", "rdna_window")
SOURCES = ("rdna_quant.cu", "rdna_quant.cuh", "rdna_regdirect.cu", "rdna_regdirect.cuh", "rdna_regdirect_a4.cu",
           "rdna_regdirect_a4.cuh", "rdna_regdirect_bf16.cu", "rdna_regdirect_bf16.cuh", "rdna_regdirect_common.cuh",
           "rdna_window.cu", "rdna_window_prepare.cuh", "rdna_window_reader.cuh", "rdna_wmma.cuh")
import bench_rdna_suite as suite  # noqa: E402  (the script's directory is on sys.path)

# The activation arguments of each lane's bench_rdna_suite.workload partial; every other device tensor it
# reaches is weight.
ACTIVATIONS = {"rdna_regdirect": lambda fn: fn.args[3:], "rdna_regdirect_a4": lambda fn: fn.args[1:],
               "rdna_regdirect_bf16": lambda fn: fn.args[:1],
               "rdna_window": lambda fn: (fn.args[0], fn.keywords["a_scale"])}


def clone(torch, obj):
    """A copy of obj whose device tensors, including cached ones in a frozen dataclass, own new storage."""
    if isinstance(obj, torch.Tensor):
        return obj.clone() if obj.is_cuda else obj
    if isinstance(obj, partial):
        return partial(clone(torch, obj.func), *(clone(torch, a) for a in obj.args),
                       **{k: clone(torch, v) for k, v in obj.keywords.items()})
    if isinstance(obj, (tuple, list)):
        items = [clone(torch, o) for o in obj]
        return type(obj)(*items) if hasattr(obj, "_fields") else type(obj)(items)
    if isinstance(obj, dict):
        return {k: clone(torch, v) for k, v in obj.items()}
    if hasattr(obj, "__dataclass_fields__"):
        copy = object.__new__(type(obj))
        for key, value in vars(obj).items():
            object.__setattr__(copy, key, clone(torch, value))
        return copy
    return obj


def tensors(torch, obj):
    """Every device tensor reachable from obj, including the planes a prepared rdna_window keeps natively."""
    if isinstance(obj, torch.Tensor):
        return [obj] if obj.is_cuda else []
    if isinstance(obj, partial):
        obj = (obj.func, *obj.args, *obj.keywords.values())
    elif isinstance(obj, dict):
        obj = tuple(obj.values())
    elif hasattr(obj, "__dataclass_fields__"):
        native = vars(obj).get("_native")
        obj = tuple(vars(obj).values()) + (tuple(native.tensors()) if hasattr(native, "tensors") else ())
    return [t for o in obj for t in tensors(torch, o)] if isinstance(obj, (tuple, list)) else []


def weight_storages(torch, lane, fn):
    """{storage pointer: bytes} of the weight planes of one call: every device tensor but its activations."""
    activations = {id(t) for t in ACTIVATIONS[lane](fn)}
    return {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in tensors(torch, fn) if id(t) not in activations and t.untyped_storage().nbytes()}


def digest(torch, out):
    return sha256(out.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def copies(torch, lane, m, k, n, cold_bytes):
    """(calls, weight bytes, unique weight bytes per copy, logical bytes, flops); every copy owns its weights."""
    from tessera import rdna_quant as quant

    fn, logical, flops = suite.workload(torch, lane, m, k, n)
    # workload counts weights + its activation inputs + the BF16 output; rebuild its inputs to subtract them.
    x = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
    inputs = ((x,) if lane == "rdna_regdirect_bf16" else quant.e2m1_group16_ue4m3_static(x, 1.)
              if lane == "rdna_regdirect_a4" else quant.fp8_per_token_dynamic(x))
    weight = logical - 2 * m * n - sum(t.nbytes for t in inputs)
    # rdna_window keeps its prepared planes in a native object that clone() cannot copy, so each of its
    # copies is a new fixture from the same seed.
    make = (lambda: suite.workload(torch, lane, m, k, n)[0]) if lane == "rdna_window" else partial(clone, torch, fn)
    calls = [fn] + [make() for _ in range(max(1, -(-cold_bytes // weight)) - 1)]
    # A cold row is cold only if no weight storage of a copy belongs to any earlier copy, and every copy
    # holds at least its priced weight bytes in storages of its own.
    seen, unique = set(), []
    for i, call in enumerate(calls):
        storages = weight_storages(torch, lane, call)
        if seen & storages.keys():
            raise AssertionError(f"{lane}: copy {i} shares a weight storage with an earlier copy")
        seen |= storages.keys()
        unique.append(sum(storages.values()))
    if min(unique) < weight:
        raise AssertionError(f"{lane}: a copy holds {min(unique)} unique weight bytes, priced {weight}")
    # Each copy runs once eagerly: its host-side index check runs here, not inside graph capture.
    if len({digest(torch, call()) for call in calls}) != 1:
        raise AssertionError(f"{lane} M={m} K={k} N={n}: cloned weights changed the output")
    return calls, weight, min(unique), logical, flops


def graph(torch, calls):
    """One HIP graph that runs every call once, so host launch time does not set the rate."""
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for call in calls:
            call()
    return g.replay


def timed(torch, step, calls_per_step, samples=15):
    def sample():
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(4):
            step()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / (4 * calls_per_step)
    sample()
    return median(sample() for _ in range(samples))


def stream(torch, mib=1024):
    x = torch.empty(mib << 20, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    us = timed(torch, lambda: y.copy_(x), 1)
    return dict(kind="copy", bytes_moved=2 * x.nbytes, median_us=us, gb_per_s=2 * x.nbytes / us / 1e3)


def provenance():
    git = partial(subprocess.run, cwd=HERE, capture_output=True, text=True)
    csrc = HERE.parent / "src/tessera/serving/csrc"
    return dict(commit=git(["git", "rev-parse", "HEAD"]).stdout.strip(),
                dirty=bool(git(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip()),
                csrc={name: sha256((csrc / name).read_bytes()).hexdigest() for name in SOURCES})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lanes", nargs="+", default=list(LANES), choices=LANES)
    parser.add_argument("--shapes", nargs="+", default=list(SHAPES))
    parser.add_argument("--m", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--cold-mib", type=int, default=256)
    parser.add_argument("--power-seconds", type=float, default=2.)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    watts = partial(lambda path: int(path.read_text()) / 1e6, suite.sensor(device))
    report = dict(schema="tessera.rdna-decode-roofline.v1", device=props.name, arch=props.gcnArchName.split(":")[0],
                  torch=str(torch.__version__), hip=torch.version.hip, cold_mib=args.cold_mib, **provenance(),
                  stream=stream(torch), rows=[])
    with torch.no_grad():  # inference tensors have no version, so the index check would rerun in capture
        for lane in args.lanes:
            for shape in args.shapes:
                n, k = map(int, shape.split("x"))
                for m in args.m:
                    calls, weight, unique, logical, flops = copies(torch, lane, m, k, n, args.cold_mib << 20)
                    cold, hot = graph(torch, calls), graph(torch, [calls[0]] * 32)
                    row = dict(lane=lane, n=n, k=k, m=m, copies=len(calls), weight_bytes=weight, unique_weight_bytes=unique,
                               logical_bytes=logical, flops=flops, sha256=digest(torch, calls[0]()),
                               cold_us=timed(torch, cold, len(calls)), hot_us=timed(torch, hot, 32))
                    window = suite.power_window(cold, torch.cuda.synchronize, watts, args.power_seconds)
                    window["calls"] *= len(calls)
                    row.update(cold_gb_per_s=weight / row["cold_us"] / 1e3, hot_gb_per_s=weight / row["hot_us"] / 1e3,
                               board=window, gflop_per_j=flops * window["calls"] / 1e9 / window["joules"])
                    print(f"{lane:20} {shape:10} M={m:<3} cold {row['cold_us']:8.2f} us "
                          f"{row['cold_gb_per_s']:7.1f} GB/s hot {row['hot_us']:8.2f} us "
                          f"{window['mean_watts']:6.1f} W {row['gflop_per_j']:7.2f} GFLOP/J", flush=True)
                    report["rows"].append(row)
                    del calls, cold, hot
                    torch.cuda.empty_cache()
    args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
