"""Time the RDNA dense short_conv and LM-head projections and audit their compiled kernels.

``isa`` compiles the standalone BF16 and W4A4 harnesses with the extension's flags. It reports
each kernel's VGPRs, SGPRs, scratch bytes and spills, and its counts of LDS-pipe shuffles, DPP
row shifts and non-temporal loads. Each WMMA K loop gets the same counts. It needs hipcc only.

``bench`` times the served dense custom ops on a ROCm device at the LFM2.5 and Qwen4 shapes.
It reports eager and HIP-graph microseconds, effective GB/s and an output SHA-256 for seeded
signed data. Equal digests on two checkouts prove that their outputs are bit-identical.

    python3 experiments/bench_rdna4_shortconv_lmhead.py isa --target gfx1201 --json-out isa.json
    python3 experiments/bench_rdna4_shortconv_lmhead.py bench --json-out bench.json
    python3 experiments/bench_rdna4_shortconv_lmhead.py compare base.json head.json

``compare`` prints each row's time on every run and exits 1 when any output digest differs.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
K = 2048
# Rows of each served role. LFM2.5 builds short_conv.in_proj as MergedColumnParallelLinear([2048] * 3).
SHAPES = {
    "short_conv.in_proj": (2048, 2048, 2048),
    "short_conv.out_proj": (2048,),
    "lfm25.lm_head": (128000,),
    "qwen4.lm_head": (248320,),
}
HARNESSES = {"bf16": "test_rdna_regdirect_bf16.hip", "a4": "test_rdna_regdirect_a4.hip"}
VARIANT = re.compile(r"regdirect_bf166kernelILi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])E"
                     r"|2a4(6kernel|12dense_kernel)ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E(?:Lb([01])E)?E")
COUNTS = {
    "ds_bpermute": re.compile(r"^\s+ds_bpermute_b32\b", re.M),
    "dpp_row_shr": re.compile(r"^\s+v_\w+.*\brow_shr:", re.M),
    "lds_load": re.compile(r"^\s+ds_(?:load|read)\w*\b", re.M),
    "global_load": re.compile(r"^\s+global_load\w*\b", re.M),
    "nt_load": re.compile(r"^\s+global_load\w*\b[^\n]*\b(?:TH_LOAD_NT\w*|nt|slc)\b", re.M),
    "wmma": re.compile(r"^\s+v_wmma\w*\b", re.M),
    "instructions": re.compile(r"^\s+[a-z]\w*(?:\s|$)", re.M),
}


def counts(text):
    return {name: len(pattern.findall(text)) for name, pattern in COUNTS.items()}


def wmma_loops(body):
    """Count each backward-branch range that holds a WMMA: the K loops, one or more per rate."""
    lines = body.splitlines()
    labels = {m[1]: i for i, line in enumerate(lines) if (m := re.match(r"^(\.LBB\w+):", line))}
    loops = []
    for i, line in enumerate(lines):
        m = re.match(r"^\s+s_c?branch\w*\s+(\.LBB\w+)", line)
        if m and labels.get(m[1], i) < i:
            text = "\n".join(lines[labels[m[1]]:i + 1])
            if COUNTS["wmma"].search(text):
                loops.append(counts(text))
    return sorted(loops, key=lambda c: c["instructions"])


def variant(name):
    m = VARIANT.search(name)
    if not m:
        return None
    if m[1]:
        p, nt, mt, dump, routed = map(int, m.groups()[:5])
        return dict(kind="bf16", P=p, NT=nt, MT=mt, dump=dump, routed=routed)
    kind, window, op, nt, mt, dump = m.groups()[5:]
    return dict(kind="a4_dense" if kind == "12dense_kernel" else "a4", L=int(window), op=int(op),
                NT=int(nt), MT=int(mt), dump=int(dump or 0))


def audit(text):
    """Return one row per producer kernel: resources from the code-object metadata and body counts."""
    rows = []
    for record in re.findall(r"^  - \.args:.*?(?=^  - \.args:|^amdhsa\.|^\.\.\.)", text, re.M | re.S):
        fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", record, re.M))
        name, kind = fields["name"], variant(fields["name"])
        if kind is None:
            continue
        body = text.split("\n" + name + ":", 1)[1].split("\n\t.size\t" + name + ",", 1)[0]
        rows.append(dict(kernel=name, variant=kind, wavefront=int(fields["wavefront_size"]),
                         vgprs=int(fields["vgpr_count"]), sgprs=int(fields["sgpr_count"]),
                         vgpr_spills=int(fields["vgpr_spill_count"]), sgpr_spills=int(fields["sgpr_spill_count"]),
                         scratch_bytes=int(fields["private_segment_fixed_size"]),
                         static_lds_bytes=int(fields["group_segment_fixed_size"]),
                         body=counts(body), k_loops=wmma_loops(body)))
    return rows


def isa(args):
    root, report = args.root.resolve(), []
    with TemporaryDirectory() as tmp:
        for family in args.harness:
            harness = HARNESSES[family]
            asm = Path(tmp) / f"{family}.s"
            subprocess.run([args.hipcc, f"--offload-arch={args.target}", "-std=c++17", "-O2", "-fno-fast-math",
                            "-ffp-contract=off", "-I", root / "src/tessera/serving/csrc", root / "tests/csrc" / harness,
                            "--offload-device-only", "-S", "-o", asm], check=True)
            report += [dict(harness=family, target=args.target, **row) for row in audit(asm.read_text())]
    bad = [r["kernel"] for r in report if r["wavefront"] != 32 or r["scratch_bytes"] or r["vgpr_spills"]
           or r["sgpr_spills"]]
    empty = [family for family in args.harness if not any(r["harness"] == family for r in report)]
    out = dict(schema="tessera.rdna4-shortconv-lmhead-isa.v1", target=args.target, root=str(root),
               sources=digests(root / "src/tessera/serving/csrc"),
               hipcc=subprocess.run([args.hipcc, "--version"], capture_output=True, text=True).stdout,
               spilling_or_scratch=bad, unparsed_harnesses=empty, kernels=report)
    args.json_out.write_text(json.dumps(out, indent=1) + "\n")
    for r in report:
        print(r["harness"], r["target"], json.dumps(r["variant"], separators=(",", ":")), "vgprs", r["vgprs"],
              "sgprs", r["sgprs"], "scratch", r["scratch_bytes"], "spills", r["vgpr_spills"], r["sgpr_spills"],
              "bpermute", r["body"]["ds_bpermute"], "row_shr", r["body"]["dpp_row_shr"], "nt", r["body"]["nt_load"])
    if bad or empty:
        raise SystemExit(f"kernels with scratch or spills: {bad}; harnesses with no parsed kernel: {empty}")


def digests(csrc):
    """SHA-256 of the native sources a run compiled or imported: the receipt names code, not a checkout."""
    return {name: sha256((csrc / name).read_bytes()).hexdigest() for name in SOURCES}


SOURCES = ("rdna_regdirect_bf16.cu", "rdna_regdirect_bf16.cuh", "rdna_regdirect_a4.cu", "rdna_regdirect_a4.cuh",
           "rdna_regdirect_common.cuh", "rdna_quant.cu", "rdna_quant.cuh", "rdna_wmma.cuh")


def codes(torch, rows, cols, rate, seed):
    return torch.randint(1 << rate, (rows, cols), generator=torch.Generator().manual_seed(seed), dtype=torch.uint8)


def bf16_role(torch, rows, rate, seed):
    from tessera.rdna_fragment_wire import repack_codes

    window = 14
    wire = repack_codes(codes(torch, rows, K, rate, seed), (rate,) * K, projection_group="down", window_bits=window)
    rng = torch.Generator().manual_seed(seed + 1)
    tables = (torch.randn(1, 1, 1 << window, generator=rng) * .05).bfloat16()
    scales = torch.linspace(.5, 1.5, rows).view(1, 1, rows)
    return dict(words=wire.words, seeds=wire.seeds, kperm=wire.kperm, rate_offsets=wire.rate_offsets,
                expert_offsets=wire.expert_offsets, tables=tables, scales=scales, rows=rows, window_bits=window)


def uniform_rep(torch, pairs, rate):
    """Tile words of one-rate codes from the wire's BODY packer, one zero-padded 512-row tile at a time.

    A tile column is 512 codes, MSB first, so a tile's packed BODY is its tile words in big-endian order.
    kernel_window_gemv.repack_window_body admits only the rates that divide 8.
    """
    import numpy as np
    from tessera.kernel_window_gemv import Repacked
    from tessera.wire import pack_body
    from tessera.window_geometry import TILE_ROWS

    rows, cols = pairs.shape
    tiles = pairs.split(TILE_ROWS)
    body = b"".join(pack_body(torch.nn.functional.pad(t, (0, 0, 0, TILE_ROWS - len(t))), (rate,) * cols) for t in tiles)
    return Repacked(torch.from_numpy(np.frombuffer(body, ">i4").astype(np.int32)), TILE_ROWS // 32 * rate * cols,
                    len(tiles), rows, cols, TILE_ROWS * len(tiles), torch.arange(cols, dtype=torch.int32),
                    torch.tensor([[rate, 0, cols, 0]], dtype=torch.int32), (rate,) * cols)


def a4_role(torch, rows, rate, seed):
    from tessera.compact_prep import WindowLutUnit
    from tessera.manifest import E2M1X2_SERVED_WINDOW_BITS as window
    from tessera.rdna_fragment_wire_a4 import repack_a4_unit

    rng = torch.Generator().manual_seed(seed + 1)
    rep = uniform_rep(torch, codes(torch, rows // 2, K, rate, seed), rate)
    unit = WindowLutUnit(rep, torch.randint(256, (1 << window,), generator=rng, dtype=torch.uint8),
                         torch.randint(256, (rows // 2 * (K // 16),), generator=rng, dtype=torch.uint8),
                         torch.arange(0x30, 0x40, dtype=torch.uint8), .5, window, rows, K, 2, 16,
                         torch.zeros(K, dtype=torch.int32), 0)
    wire = repack_a4_unit(unit)
    return {**{name: getattr(wire, name) for name in A4_PLANES}, "rows": rows, "window_bits": window}


BF16_PLANES = ("words", "seeds", "kperm", "rate_offsets", "expert_offsets", "tables", "scales")
A4_PLANES = ("words", "seeds", "kperm", "rate_offsets", "expert_offsets", "tables", "scale_plane", "scale_lut",
             "weight_global")


def served(torch, family, roles):
    """The served dense custom op over per-role planes, exactly as the prepared module calls it."""
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    names = BF16_PLANES if family == "bf16" else A4_PLANES
    planes = [[role[name].cuda() for role in roles] for name in names]
    rows, windows = [r["rows"] for r in roles], [r["window_bits"] for r in roles]
    if family == "bf16":
        return (lambda x: rdna_window_dispatch._rdna_dense_bf16(x, *planes, rows, windows)), planes
    return (lambda x: rdna_a4_dispatch._rdna_dense_e2m1(x, *planes, rows, windows, 1.)), planes


def timed(torch, call, warmup, iters, graph_calls):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for begin, end in events:
        begin.record()
        call()
        end.record()
    torch.cuda.synchronize()
    eager = median(a.elapsed_time(b) * 1e3 for a, b in events)
    try:
        return eager, graphed(torch, call, iters, graph_calls), None
    except RuntimeError as error:  # keep the eager row; the report names the capture failure
        torch.cuda.synchronize()
        return eager, None, str(error)


def graphed(torch, call, iters, graph_calls):
    """Median microseconds per call of a HIP graph that replays graph_calls calls, as vLLM decode does."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(graph_calls):
                call()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    replays = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for begin, end in replays:
        begin.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) * 1e3 for a, b in replays) / graph_calls


def bench(args):
    import torch
    import tessera
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token

    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("bench requires a ROCm device")
    arch = probed_platform_token(0, torch)
    if arch not in SUPPORTED_RDNA_ARCHS:
        raise SystemExit(f"unsupported RDNA target {arch}")
    x = torch.randn(max(args.m), K, generator=torch.Generator().manual_seed(2482)).bfloat16().cuda()
    rows = []
    for family in args.family:
        build = bf16_role if family == "bf16" else a4_role
        for shape in args.shape:
            for rate in args.rates:
                # Weights load outside inference mode, as a served module's do. Their index planes keep the
                # version counters that let a W4A4 call skip its host index check, so a capture reads no host data.
                roles = [build(torch, n, rate, 17 * rate + i) for i, n in enumerate(SHAPES[shape])]
                call, planes = served(torch, family, roles)
                weight_bytes = sum(t.nbytes for group in planes for t in group)
                with torch.inference_mode():
                    for m in args.m:
                        xm = x[:m].contiguous()
                        out = call(xm)
                        eager, graph, error = timed(torch, lambda: call(xm), args.warmup, args.iters, args.graph_calls)
                        moved = weight_bytes + xm.nbytes + out.nbytes
                        row = dict(family=family, shape=shape, roles=list(SHAPES[shape]), k=K, rate=rate, m=m,
                                   eager_us=eager, graph_us=graph, graph_error=error, weight_bytes=weight_bytes,
                                   effective_gb_s=moved / (graph or eager) / 1e3,
                                   output_sha256=sha256(out.cpu().view(torch.int16).numpy().tobytes()).hexdigest())
                        rows.append(row)
                        print(f"{family} {shape} R={rate} M={m}: eager {eager:.1f} us, graph {graph or error} us, "
                              f"{row['effective_gb_s']:.1f} GB/s, sha256 {row['output_sha256'][:16]}", flush=True)
                    del planes, roles
                    torch.cuda.empty_cache()
    props = torch.cuda.get_device_properties(0)
    package = Path(tessera.__file__).resolve().parent
    head = subprocess.run(["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = dict(schema="tessera.rdna4-shortconv-lmhead-bench.v1", arch=arch, device=props.name,
                  wgps=props.multi_processor_count, torch=torch.__version__, hip=torch.version.hip,
                  tessera=str(package), commit=head, sources=digests(package / "serving/csrc"),
                  warmup=args.warmup, iters=args.iters, graph_calls=args.graph_calls, rows=rows)
    args.json_out.write_text(json.dumps(report, indent=1) + "\n")


def compare(args):
    runs = [json.loads(path.read_text()) for path in args.runs]
    key = lambda r: (r["family"], r["shape"], r["rate"], r["m"])
    tables = [{key(r): r for r in run["rows"]} for run in runs]
    print("family shape rate m " + " ".join(f"{run['commit'][:9]}_us" for run in runs) + " speedup digests")
    mismatched = 0
    for k in sorted(set.intersection(*(set(t) for t in tables))):
        rows = [t[k] for t in tables]
        us = [r["graph_us"] or r["eager_us"] for r in rows]
        same = len({r["output_sha256"] for r in rows}) == 1
        mismatched += not same
        print(*k, *(f"{u:.2f}" for u in us), f"{us[0] / us[-1]:.3f}x", "equal" if same else "DIFFER")
    if mismatched:
        raise SystemExit(f"{mismatched} rows differ in output bits")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("isa", help="compile the harnesses and audit every producer kernel")
    a.add_argument("--target", choices=("gfx1201", "gfx1151"), default="gfx1201")
    a.add_argument("--root", type=Path, default=ROOT, help="checkout whose sources to compile")
    a.add_argument("--harness", nargs="+", choices=tuple(HARNESSES), default=list(HARNESSES))
    a.add_argument("--hipcc", default=os.environ.get("HIPCC", "hipcc"))
    a.add_argument("--json-out", type=Path, required=True)
    b = sub.add_parser("bench", help="time the served dense ops on a ROCm device")
    b.add_argument("--family", nargs="+", choices=("bf16", "a4"), default=["bf16", "a4"])
    b.add_argument("--shape", nargs="+", choices=tuple(SHAPES), default=list(SHAPES))
    b.add_argument("--rates", nargs="+", type=int, choices=range(1, 9), default=[4, 5, 6, 7, 8])
    b.add_argument("--m", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--iters", type=int, default=50)
    b.add_argument("--graph-calls", type=int, default=20)
    b.add_argument("--json-out", type=Path, required=True)
    c = sub.add_parser("compare", help="compare bench reports; the first is the baseline")
    c.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    {"isa": isa, "bench": bench, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
