"""Qwen4-35B-A3B roofline for the W4A8 RDNA register-direct kernels (`rdna_regdirect.cu`).

isa    Compile a checkout's tests/csrc/test_rdna_regdirect.hip for one target through that checkout's
       own `check_rdna_regdirect.py --compile-only` gate (Wave32, zero spills, zero private bytes and
       zero static LDS), then list each kernel's VGPRs, SGPRs, scratch, LDS and its static
       wait, load and WMMA instruction counts from the saved assembly.
bench  Time dense projections, routed E=256 top_k=8 MoE projections, the top-k route and the token
       sum on the current ROCm device with HIP events: median microseconds, logical GB/s and TFLOP/s.
       Each row also records the SHA-256 of one output. Inputs come from one seeded generator, so a
       base and a head run with the same arguments must give the same digests (bit-exact outputs).

For an A/B, run each checkout in its own process with --checkout. The JIT module name carries a
digest of its sources, so two checkouts never share a build. Both modes write JSON stamped with
the checkout's commit, its dirty state and the SHA-256 of the three kernel sources.
"""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

SOURCES = ("rdna_regdirect.cu", "rdna_regdirect.cuh", "rdna_regdirect_common.cuh")
EXPERTS, TOP_K, HIDDEN, INTER, WINDOW, LIMIT = 256, 8, 2048, 512, 12, 7.
DENSE = ("2048x2048", "2048x6144", "6144x2048", "4096x2048", "248320x2048")  # rows x K
LOADS = {"nt_b32": r"(?:global|flat)_load_(?:b32|dword)\b[^\n]*(?:TH_LOAD_NT|\bslc\s+dlc\b)",
         "global_load": r"(?:global|flat|buffer)_load_\w+", "ds_load": r"ds_(?:load|read)\w*",
         "wait": r"s_wait(?:cnt|_\w+)\b", "wmma": r"v_wmma_\w+"}


def provenance(checkout):
    git = partial(subprocess.run, cwd=checkout, capture_output=True, text=True, check=True)
    csrc = checkout / "src/tessera/serving/csrc"
    return dict(checkout=str(checkout), commit=git(["git", "rev-parse", "HEAD"]).stdout.strip(),
                dirty=bool(git(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip()),
                sources={name: sha256((csrc / name).read_bytes()).hexdigest() for name in SOURCES})


def label(name):
    m = re.search(r"(6kernel|13kernel_paired)ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E(?:Lb([01])E)?", name)
    if not m:
        return re.sub(r"^_ZN7tessera4rdna(?:9regdirect)?", "", name)
    kind = "paired" if m[1] == "13kernel_paired" else "dump" if m[6] == "1" else "kernel"
    return f"{kind} L={m[2]} P={m[3]} NT={m[4]} MT={m[5]}"


def isa_rows(text):
    """One row per kernel in the assembly: metadata resources and static instruction counts."""
    meta = {}
    for record in re.split(r"(?m)^  - ", text.split(".amdgpu_metadata", 1)[1]):
        fields = dict(re.findall(r"(?m)^    \.(\w+):\s+(\S+)", record))
        if "name" in fields:
            meta[fields["name"]] = fields
    rows = []
    for match in re.finditer(r"\.amdhsa_kernel (\w+)\n(.*?)\.end_amdhsa_kernel", text, re.S):
        name = match[1]
        body = text[text.rindex(name + ":", 0, match.start()):match.start()]
        fields = meta[name]
        rows.append(dict(kernel=label(name), symbol=name, wave=int(fields["wavefront_size"]),
                         **{key: int(fields[key]) for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count",
                                                              "sgpr_spill_count", "private_segment_fixed_size",
                                                              "group_segment_fixed_size")},
                         **{key: len(re.findall(rf"(?m)^\s*{pattern}", body)) for key, pattern in LOADS.items()}))
    return rows


def isa(args):
    with tempfile.TemporaryDirectory() as tmp:
        asm = Path(tmp) / "kernel.s"
        gate = subprocess.run([sys.executable, str(args.checkout / "tests/csrc/check_rdna_regdirect.py"), args.arch,
                               "--compile-only", "--save-isa", str(asm)], cwd=args.checkout)
        if not asm.exists():
            raise SystemExit(f"the compile failed before the gate saved assembly (exit {gate.returncode})")
        rows = isa_rows(asm.read_text())
    bad = [r["kernel"] for r in rows if r["vgpr_spill_count"] or r["sgpr_spill_count"]
           or r["private_segment_fixed_size"]]
    report = dict(schema="tessera.rdna4-qwen4-isa.v1", arch=args.arch, gate_exit=gate.returncode,
                  spilling_kernels=bad, **provenance(args.checkout), rows=rows)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print("kernel,VGPRs,SGPRs,scratch,static_LDS,spills,waits,global_loads,nt_b32,ds_loads,wmma")
    for r in rows:
        print(f"{r['kernel']},{r['vgpr_count']},{r['sgpr_count']},{r['private_segment_fixed_size']},"
              f"{r['group_segment_fixed_size']},{r['sgpr_spill_count']}/{r['vgpr_spill_count']},{r['wait']},"
              f"{r['global_load']},{r['nt_b32']},{r['ds_load']},{r['wmma']}")
    if gate.returncode or bad:
        raise SystemExit(f"gate exit {gate.returncode}; kernels with spills or scratch: {bad}")


def timed(torch, call, seconds):
    """Median microseconds per call. Each sample batches calls to about 2 ms, and a row takes
    about `seconds` (3 to 31 samples), so a 10 ms lm_head call and a 10 us decode call both fit."""
    def batch(reps):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(reps):
            call()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / reps
    one = min(batch(1) for _ in range(3))
    reps = max(1, min(100, round(2000 / one)))
    batch(reps)
    samples = max(3, min(31, int(seconds * 1e6 / (reps * one))))
    return median(batch(reps) for _ in range(samples))


def digest(torch, result):
    """SHA-256 of an output tensor, or of a route table's offsets, sorted routes and weights."""
    tensors = [result] if isinstance(result, torch.Tensor) else [result.offsets, result.flat_sorted, result.rw_sorted]
    h = sha256()
    for t in tensors:
        h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def stack(torch, experts, projections, rows, k, rate, gen):
    from tessera.rdna_fragment_wire import repack_codes

    codes = torch.randint(1 << rate, (experts, projections, rows, k), dtype=torch.uint8, generator=gen)
    wire = repack_codes(codes, [(rate,) * k] * experts, projection_group="down" if projections == 1 else "gate_up",
                        window_bits=WINDOW)
    del codes
    palette = torch.linspace(-4., 4., 256).to(torch.float8_e4m3fn).view(torch.uint8)
    table = palette[torch.randint(256, (1 << WINDOW,), generator=gen)]
    scale = .5 + torch.rand(experts, projections, rows, generator=gen)
    return wire.to("cuda"), table.cuda(), scale.cuda(), wire.residency_bytes() + table.nbytes + scale.nbytes


def activations(torch, rows, k, terms, gen):
    x = torch.randn(rows, k, generator=gen).to(torch.float8_e4m3fn).cuda()
    scale = (.25 + torch.rand(rows, generator=gen)).cuda()
    pair = {} if terms == 1 else dict(x_lo=x.clone(), a_scale_lo=scale * 2 ** -4)
    return x, scale, pair


def bench(args):
    sys.path.insert(0, str(args.checkout / "src"))
    import torch
    from tessera import rdna_quant
    from tessera import rdna_regdirect as rd

    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("bench requires a ROCm device")
    arch = rdna_quant.probed_platform_token(0, torch)
    gen = torch.Generator().manual_seed(4256)
    rows_out = []

    def record(kind, shape, tokens, terms, rate, call, nbytes, flops):
        out = digest(torch, call())
        us = timed(torch, call, args.seconds)
        rows_out.append(dict(kind=kind, shape=shape, tokens=tokens, terms=terms, rate=rate, median_us=us, sha256=out,
                             logical_bytes=nbytes, flops=flops, gb_per_s=nbytes / us / 1e3,
                             tflop_per_s=flops / us / 1e6 if flops else None))
        print(f"{kind:8} {shape:12} M={tokens:<5} T{terms} R={rate} {us:10.2f} us {nbytes / us / 1e3:8.1f} GB/s"
              + (f" {flops / us / 1e6:7.3f} TFLOP/s" if flops else "") + f" {out[:16]}", flush=True)

    with torch.inference_mode():
        for rate in args.rates:
            for name in args.dense:
                rows, k = map(int, name.split("x"))
                wire, table, scale, wbytes = stack(torch, 1, 1, rows, k, rate, gen)
                for m in args.tokens:
                    for terms in args.terms:
                        x, sa, pair = activations(torch, m, k, terms, gen)
                        call = partial(rd.forward, wire, table, scale, x, sa, **pair)
                        record("dense", name, m, terms, rate, call, wbytes + terms * m * k + 2 * m * rows,
                               2 * m * rows * k * terms)
                del wire
            moe = {name: stack(torch, EXPERTS, p, rows, k, rate, gen)
                   for name, p, rows, k in (("w13", 2, INTER, HIDDEN), ("w2", 1, HIDDEN, INTER))}
            for m in args.tokens:
                logits = torch.randn(m, EXPERTS, generator=gen).cuda()
                routing = rd.topk_route(logits, top_k=TOP_K)
                active = int((torch.diff(routing.offsets)[:EXPERTS] > 0).sum())
                routes = m * TOP_K
                for terms in args.terms:
                    for name, p, rows, k, mode in (("w13", 2, INTER, HIDDEN, 0), ("w2", 1, HIDDEN, INTER, 1)):
                        wire, table, scale, wbytes = moe[name]
                        x, sa, pair = activations(torch, m if mode == 0 else routes, k, terms, gen)
                        call = partial(rd.forward, wire, table, scale, x, sa, routing=routing, a_row_mode=mode,
                                       limit=LIMIT, **pair)
                        record("moe", name, m, terms, rate, call,
                               wbytes * active // EXPERTS + terms * x.numel() + 2 * routes * rows,
                               2 * routes * p * rows * k * terms)
                if rate == args.rates[0]:
                    record("topk", f"E{EXPERTS}k{TOP_K}", m, 1, 0, partial(rd.topk_route, logits, top_k=TOP_K),
                           logits.nbytes + 8 * routes, 0)
                    routed = torch.randn(routes, HIDDEN, generator=gen).bfloat16().cuda()
                    record("sum", f"k{TOP_K}x{HIDDEN}", m, 1, 0, partial(rd.token_sum, routed, TOP_K),
                           routed.nbytes + routed.nbytes // TOP_K, 0)
            del moe
    report = dict(schema="tessera.rdna4-qwen4-bench.v1", arch=arch, device=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), hip=torch.version.hip, seconds_per_row=args.seconds,
                  **provenance(args.checkout), rows=rows_out)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("isa", "bench"))
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--arch", choices=("gfx1201", "gfx1151"), default="gfx1201", help="isa target")
    parser.add_argument("--rates", type=int, nargs="+", default=[4], choices=range(1, 9))
    parser.add_argument("--dense", nargs="*", default=list(DENSE), choices=DENSE, help="rows x K")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8, 16, 32, 512, 2048])
    parser.add_argument("--terms", type=int, nargs="+", default=[1, 2], choices=(1, 2))
    parser.add_argument("--seconds", type=float, default=.5, help="timing budget per row")
    args = parser.parse_args()
    args.checkout = args.checkout.resolve()
    if args.json_out.resolve().is_relative_to(args.checkout):
        parser.error("write --json-out outside the checkout, so its git state stays clean")
    (isa if args.mode == "isa" else bench)(args)


if __name__ == "__main__":
    main()
