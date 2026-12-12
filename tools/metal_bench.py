"""Reproducible M5 Pro benchmark of the Tessera Metal kernels (tessera#2567).

Run on the Mac, from the repository root, on AC power:

    PYTHONPATH=src:tests python tools/metal_bench.py --out receipt.json [--only dense,gather,prefill,moe]

Every timed block holds ``flock`` on the shared GPU lock (``~/tessera-mac/probes/.gpu_bench.lock``) for
that block only, never for the CPU parity before it.  A block runs only on AC power, after a
``powermetrics`` sample shows >= 90 % GPU idle residency.  The stream control cycles through distinct
word ranges and reports their total size. It cannot prove a DRAM read.  A rep is >= 100 ms, and the arms of a
block interleave rep by rep.  Graph building and ``mx.eval`` are timed apart.  In the same hold, the
block times a no-op kernel with the arm's bindings and grid (the dispatch floor), a stream read of the
weight words and stock MLX at the same shape.  Each Tessera arm passes parity against
``metal_reference`` (sampled rows, the any-order NAX bound) before it is timed.

Bytes per call: words + column metadata + scales of the units the call reads; the decode tables
(16-32 KiB, cache resident) are not counted.  GPU power: ``powermetrics`` ``gpu_power`` at 200 ms
over a sustained loop of the arm.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import _metal_synth as sy  # noqa: E402
from tessera import metal_kernels as mk  # noqa: E402
from tessera import metal_ops as mo  # noqa: E402
from tessera import metal_reference as ref  # noqa: E402

LOCK = Path.home() / "tessera-mac" / "probes" / ".gpu_bench.lock"
MIN_REP_S, CYCLE_BYTES, IDLE_MIN, IDLE_WAIT_S, REPS = 0.1, 288 << 20, 90.0, 1800.0, 5
RUNGS = {"TESSERA_BF16_K1": 1024, "TESSERA_E4M3_K1": 1024, "TESSERA_E2M1_K2": 896}
#: E2M1 at q256 960: a two-run (rate 7 and 8) table, the case PR 2's prototype ran 7x slow at M = 1
E2M1_TWO_RUN = 960
DENSE = {"o_proj": (2048, 2048), "in_proj_qkv": (8192, 2048), "lm_head": (128000, 2048)}
MOE = {"qwen4": dict(experts=256, k=8, hidden=2048, inter=512), "lfm25": dict(experts=32, k=4, hidden=2048, inter=1792)}
GB = 1e9


def _run(cmd) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def power_source() -> str:
    m = re.search(r"drawing from '([^']+)'", _run(["pmset", "-g", "batt"]))
    return m.group(1) if m else "unknown"


def gpu_samples(ms: int = 400, n: int = 1) -> "tuple[list[float], list[float]]":
    """(idle residency %, GPU power W) per ``powermetrics`` sample (needs ``sudo -n``)."""
    out = _run(["sudo", "-n", "powermetrics", "--samplers", "gpu_power", "-i", str(ms), "-n", str(n)])
    return ([float(v) for v in re.findall(r"GPU idle residency:\s*([\d.]+)%", out)],
            [float(v) / 1000 for v in re.findall(r"GPU Power:\s*(\d+) mW", out)])


@contextlib.contextmanager
def gpu_block(name: str):
    """Hold the shared GPU lock for one timed block, on AC power, after the GPU is seen >= IDLE_MIN % idle."""
    with open(LOCK, "a") as fh:
        t = time.perf_counter()
        fcntl.flock(fh, fcntl.LOCK_EX)
        gate = {"block": name, "lock_wait_s": round(time.perf_counter() - t, 3), "power": power_source()}
        try:
            t = time.perf_counter()
            while gate["power"] != "AC Power" and time.perf_counter() - t < IDLE_WAIT_S:   # wait, holding nothing
                fcntl.flock(fh, fcntl.LOCK_UN)
                time.sleep(10)
                fcntl.flock(fh, fcntl.LOCK_EX)
                gate["power"] = power_source()
            gate["ac_wait_s"] = round(time.perf_counter() - t, 1)
            if gate["power"] != "AC Power":
                raise SystemExit(f"{name}: drawing from {gate['power']!r}; a timed block needs AC power")
            t = time.perf_counter()
            while True:
                idle = (gpu_samples()[0] or [None])[0]
                if idle is not None and idle >= IDLE_MIN or time.perf_counter() - t > IDLE_WAIT_S:
                    break
                time.sleep(5)
            gate.update(idle_pct=idle, idle_wait_s=round(time.perf_counter() - t, 1))
            if idle is None or idle < IDLE_MIN:
                raise SystemExit(f"{name}: GPU idle residency {idle} % stayed below {IDLE_MIN} %")
            yield gate
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def time_arms(arms: dict) -> dict:
    """``arms``: name -> (list of zero-arg calls, mean bytes per call).  Interleaved reps of >= 100 ms."""
    for calls, _ in arms.values():
        mx.eval([c() for c in calls])
    rounds = {}
    for name, (calls, _) in arms.items():
        t = time.perf_counter()
        mx.eval([c() for c in calls])
        rounds[name] = max(1, math.ceil(MIN_REP_S / max(time.perf_counter() - t, 1e-6)))
    build = {n: [] for n in arms}
    evals = {n: [] for n in arms}
    for _ in range(REPS):
        for name, (calls, _) in arms.items():
            b = e = 0.0
            for _ in range(rounds[name]):
                t0 = time.perf_counter()
                outs = [c() for c in calls]
                t1 = time.perf_counter()
                mx.eval(outs)
                b, e = b + t1 - t0, e + time.perf_counter() - t1
            per = rounds[name] * len(calls)
            build[name].append(b / per)
            evals[name].append(e / per)
    out = {}
    for name, (calls, nbytes) in arms.items():
        med = statistics.median(evals[name])
        out[name] = {"eval_us_median": med * 1e6, "eval_us_min": min(evals[name]) * 1e6,
                     "eval_us_max": max(evals[name]) * 1e6, "build_us_median": statistics.median(build[name]) * 1e6,
                     "calls_per_rep": rounds[name] * len(calls), "calls_per_cycle": len(calls), "bytes_per_call": nbytes,
                     "GBps": nbytes / med / GB if nbytes else None}
        if name == "stream":
            distinct = round(nbytes * len(calls))
            out[name].update(distinct_word_bytes=distinct, meets_cycle_bytes=distinct >= CYCLE_BYTES)
    return out


def gpu_power(calls, seconds: float = 3.0) -> dict:
    """Median GPU power over a sustained loop of ``calls`` (one powermetrics run beside it)."""
    n = max(4, int(seconds * 5))
    proc = subprocess.Popen(["sudo", "-n", "powermetrics", "--samplers", "gpu_power", "-i", "200", "-n", str(n)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    t = time.perf_counter()
    while proc.poll() is None and time.perf_counter() - t < seconds + 5:
        mx.eval([c() for c in calls])
    out = proc.communicate(timeout=30)[0]
    watts = [float(v) / 1000 for v in re.findall(r"GPU Power:\s*(\d+) mW", out)]
    return {"gpu_W_median": statistics.median(watts[1:]) if len(watts) > 1 else None, "samples": len(watts)}


# ---------------------------------------------------------------------------
# units, parity, controls
# ---------------------------------------------------------------------------


def unit_bytes(planes) -> int:
    scales = planes.row_scale.nbytes if planes.row_scale is not None else planes.scale_plane.nbytes + 64
    return planes.words.nbytes + 12 * planes.cols + scales


def dense_copies(family: str, rows: int, cols: int, q256: int, seed: int = 0):
    """Distinct synthetic units whose bytes sum past CYCLE_BYTES, on one table bank."""
    planes, bank = sy.synth_planes(family, rows, cols, q256, seed=seed, initial_state=False)
    n = max(1, math.ceil(CYCLE_BYTES / planes.words.nbytes))
    units = [planes] + [sy.synth_planes(family, rows, cols, q256, seed=seed + i, bank=bank, table_seed=seed,
                                        initial_state=False)[0] for i in range(1, n)]
    tables = mo.upload_metal_table_bank(bank)
    return units, bank, [mo.upload_metal_planes(p, tables) for p in units]


def _output(call, dtype):
    y = call()
    if y.dtype != dtype:
        raise SystemExit(f"parity failed: expected {dtype}, got {y.dtype}")
    got = np.asarray(y.astype(mx.float32))
    if not np.isfinite(got).all():
        raise SystemExit("parity failed: nonfinite output")
    return got


def _fp16_ratio(got, want, bound):
    # The timed epilogue rounds the bounded FP32 result to FP16.
    fp = np.finfo(np.float16)
    bound = bound + (fp.eps * (np.abs(want) + bound) + fp.smallest_subnormal) / 2
    ratio = np.abs(got - want) / bound
    if not all(np.isfinite(a).all() for a in (want, bound, ratio)):
        raise SystemExit("parity failed: nonfinite reference, bound or ratio")
    worst = float(ratio.max())
    if worst > 1:
        raise SystemExit(f"parity failed: worst error / bound {worst}")
    return worst


def dense_parity(planes, bank, call, x: mx.array):
    ids = np.unique(np.r_[0, planes.rows - 1, np.random.default_rng(0).integers(0, planes.rows, 61)])
    w = ref.gather_metal_rows(planes, bank, ids).astype(np.float64)
    xs = np.array(x.astype(mx.float32)).astype(np.float64)
    y = _output(call, mx.float16)[:, ids]
    want = xs @ w.T
    n = planes.cols + 8
    bound = n * 2.0 ** -24 / (1 - n * 2.0 ** -24) * (np.abs(xs) @ np.abs(w).T) + 1e-30
    return dict(dtype="float16", worst_ratio=_fp16_ratio(y, want, bound))


_NOOP: dict = {}


def noop(bound: dict, grid, threadgroup) -> mx.array:
    """A kernel that binds ``bound`` and writes one float: the launch floor at this grid."""
    names = tuple(sorted(bound))
    if names not in _NOOP:
        _NOOP[names] = mx.fast.metal_kernel(name="tk_bench_noop_" + hashlib.sha1("".join(names).encode()).hexdigest()[:8],
                                            input_names=list(names), output_names=["out"],
                                            source="if (thread_position_in_grid.x == 0) out[0] = 0.0f;")
    return _NOOP[names](inputs=[bound[n] for n in names], grid=grid, threadgroup=threadgroup,
                        output_shapes=[(1,)], output_dtypes=[mx.float32])[0]


def stock_copies(rows: int, cols: int):
    """Distinct BF16 weights of the shape and distinct 4-bit (group 64) ones, each set past CYCLE_BYTES."""
    def make(n, quantize):
        out = []
        for i in range(n):
            w = mx.random.normal((rows, cols), key=mx.random.key(i)).astype(mx.bfloat16)
            out.append(mx.quantize(w, group_size=64, bits=4) if quantize else w)
            mx.eval(out[-1])
        return out
    q_bytes = rows * cols // 2 + rows * cols // 64 * 4
    return make(math.ceil(CYCLE_BYTES / (2 * rows * cols)), False), make(math.ceil(CYCLE_BYTES / q_bytes), True)


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------


def bench_dense(receipt: dict, m: int = 1) -> None:
    for shape, (rows, cols) in DENSE.items():
        ws, q4 = stock_copies(rows, cols)
        for family, q256 in [*RUNGS.items(), ("TESSERA_E2M1_K2", E2M1_TWO_RUN)]:
            units, bank, arrs = dense_copies(family, rows, cols, q256)
            x = mx.random.normal((m, cols), key=mx.random.key(1)).astype(mx.float16)
            xb = x.astype(mx.bfloat16)      # stock MLX at its own dtype: float16 x bfloat16 would promote to float32
            cfg = mo.gemv_cfg(arrs[0].arity, m)
            grid = (-(-arrs[0].code_rows // (cfg.g * cfg.rb)) * -(-m // cfg.mt) * cfg.threads, 1, 1)
            nb = unit_bytes(units[0])
            arms = {
                "tessera": ([lambda a=a: mo.metal_dense(a, x) for a in arrs], nb),
                "noop": ([lambda a=a: noop({"x": x, **a.bind()}, grid, (cfg.threads, 1, 1)) for a in arrs], 0),
                "stream": ([lambda a=a: mx.sum(a.words[:-mk.PAD_WORDS]) for a in arrs], units[0].words.nbytes),
                "mlx_bf16": ([lambda w=w: xb @ w.T for w in ws], 2 * rows * cols),
                "mlx_q4": ([lambda q=q: mx.quantized_matmul(xb, *q, transpose=True, group_size=64, bits=4) for q in q4],
                           sum(a.nbytes for a in q4[0])),
            }
            parity = {"tessera": dense_parity(units[0], bank, arms["tessera"][0][0], x)}
            key = f"dense {shape} {family} q{q256} M{m}"
            with gpu_block(key) as gate:
                res = time_arms(arms)
                res["tessera"].update(gpu_power(arms["tessera"][0]))
            add(receipt, key, gate, res, parity=parity, rows=rows, cols=cols, path=mo.dense_path(arrs[0], m),
                schedule=cfg.tag(), rate_max=arrs[0].rate_max)
            del units, arrs
        del ws, q4


def bench_prefill(receipt: dict) -> None:
    rows, cols = DENSE["in_proj_qkv"]
    for family, q256 in RUNGS.items():
        units, bank, arrs = dense_copies(family, rows, cols, q256)
        for m in (8, 64, 192, 512):
            x = mx.random.normal((m, cols), key=mx.random.key(m)).astype(mx.float16)
            arms = {path: ([lambda a=a, f=f: f(a, x, mx.float16) for a in arrs], unit_bytes(units[0]))
                    for path, f in (("gemv", mo.metal_dense_gemv), ("p1", mo.metal_dense_prefill))}
            parity = {name: dense_parity(units[0], bank, calls[0], x) for name, (calls, _) in arms.items()}
            key = f"prefill in_proj_qkv {family} q{q256} M{m}"
            with gpu_block(key) as gate:
                res = time_arms(arms)
            for r in res.values():
                r["TFLOPS"] = 2 * m * rows * cols / (r["eval_us_median"] * 1e-6) / 1e12
            add(receipt, key, gate, res, parity=parity, dispatched=mo.dense_path(arrs[0], m))
        del units, arrs


def bench_gather(receipt: dict) -> None:
    rows, cols = 128000, 2048
    for family, q256 in RUNGS.items():
        units, bank, arrs = dense_copies(family, rows, cols, q256)
        for b in (1, 64):
            ids = mx.array(np.random.default_rng(b).integers(0, rows, b).astype(np.int32))
            want = ref.gather_metal_rows(units[0], bank, np.array(ids))
            arms = {"tessera": ([lambda a=a: mo.metal_gather_rows(a, ids, mx.bfloat16) for a in arrs],
                                b * unit_bytes(units[0]) // rows),
                    "noop": ([lambda a=a: noop({"ids": ids, **a.bind()}, (-(-cols // 256) * 256, b, 1), (256, 1, 1))
                              for a in arrs], 0)}
            got = _output(arms["tessera"][0][0], mx.bfloat16)
            rounded = np.asarray(mx.array(want).astype(mx.bfloat16).astype(mx.float32))
            if not np.array_equal(got.view(np.uint32), rounded.view(np.uint32)):
                raise SystemExit(f"gather {family}: parity failed")
            key = f"gather lm_head {family} q{q256} B{b}"
            with gpu_block(key) as gate:
                res = time_arms(arms)
            add(receipt, key, gate, res, parity={"tessera": dict(dtype="bfloat16", bit_exact=True)})
        del units, arrs


def moe_layers(family: str, q256: int, spec: dict):
    """Routed layers whose bytes sum past CYCLE_BYTES (each layer its own random experts)."""
    stacks = []
    while not stacks or sum(sum(p.words.nbytes for p in s.projections) for s, _ in stacks) < CYCLE_BYTES:
        stacks.append(sy.synth_routed(family, spec["experts"], spec["hidden"], spec["inter"], q256, seed=len(stacks)))
    return stacks, [mo.upload_metal_routed_stack(s, mo.upload_metal_table_bank(b)) for s, b in stacks]


def moe_parity(stack, bank, call, x: mx.array, ids: np.ndarray):
    """Worst error / bound of the first token's pairs, from each used expert's gathered weights."""
    gate, up, down = stack.projections
    y = _output(call, mx.float16)
    xs = np.array(x.astype(mx.float32)).astype(np.float64)
    worst = 0.0
    for j, e in enumerate(ids[0]):
        wg, wu, wd = (ref.gather_metal_rows(p.experts[e], bank, np.arange(p.experts[e].rows)).astype(np.float64)
                      for p in (gate, up, down))
        g, u = wg @ xs[0], wu @ xs[0]
        silu = g / (1 + np.exp(-g))
        h = silu * u
        want = wd @ h
        n = max(wg.shape[1], wd.shape[1]) + 8
        gam = n * 2.0 ** -24 / (1 - n * 2.0 ** -24)
        bh = 1.1 * gam * (np.abs(wg) @ np.abs(xs[0])) * (np.abs(u) + gam * (np.abs(wu) @ np.abs(xs[0]))) \
            + gam * np.abs(silu) * (np.abs(wu) @ np.abs(xs[0])) + 8 * 2.0 ** -24 * np.abs(h)
        bound = np.abs(wd) @ bh + gam * (np.abs(wd) @ (np.abs(h) + bh)) + 1e-30
        worst = max(worst, _fp16_ratio(y[0, j], want, bound))
    return dict(dtype="float16", worst_ratio=worst)


def live_bytes(ra, experts: int) -> int:
    """Live bytes of ``experts`` distinct experts' words (excluding tile padding), column metadata and scales."""
    per = 0.0
    for p in (ra.gate, ra.up, ra.down):
        live_frac = p.code_rows / p.rows_p
        per += ((p.words.nbytes - 4 * mk.PAD_WORDS) / p.n_experts) * live_frac + 12 * p.cols + (
            4 * p.rows if p.rs is not None else p.splane_n)
    return int(experts * per)


def _stream_moe_words(layers, n_bytes: int):
    """Partition the unpadded words once. Charge the last partial call at its actual size."""
    calls, ranges = [], []
    capacity = max(1, n_bytes // 4)
    remaining = capacity
    total = 0
    for ra in layers:
        for p in (ra.gate, ra.up, ra.down):
            start, end = 0, p.words.size - mk.PAD_WORDS
            total += end
            while start < end:
                take = min(remaining, end - start)
                ranges.append(p.words[start:start + take])
                start += take
                remaining -= take
                if not remaining:
                    calls.append(lambda parts=ranges: [mx.sum(a) for a in parts])
                    ranges, remaining = [], capacity
    if ranges:
        calls.append(lambda parts=ranges: [mx.sum(a) for a in parts])
    return calls, 4 * total / len(calls)


def stock_moe(spec: dict, n_layers: int):
    """Stock mlx-lm ``QuantizedSwitchGLU`` weights (4-bit, group 64), one set per layer."""
    layers = []
    for i in range(n_layers):
        shapes = ((spec["inter"], spec["hidden"]),) * 2 + ((spec["hidden"], spec["inter"]),)
        ws = []
        for j, (r, c) in enumerate(shapes):
            w = mx.random.normal((spec["experts"], r, c), key=mx.random.key(97 * i + j)).astype(mx.bfloat16)
            ws.append(mx.quantize(w, group_size=64, bits=4))
            mx.eval(ws[-1])
        layers.append(ws)
    return layers


def stock_switch_glu(x: mx.array, ids: mx.array, ws) -> mx.array:
    xe = mx.expand_dims(x, (-2, -3))
    gate, up = (mx.gather_qmm(xe, *w, rhs_indices=ids, transpose=True, group_size=64, bits=4) for w in ws[:2])
    h = gate * mx.sigmoid(gate) * up
    return mx.gather_qmm(h, *ws[2], rhs_indices=ids, transpose=True, group_size=64, bits=4).squeeze(-2)


def moe_grids(ra, plan, t: int, k: int):
    """The (grid, threadgroup) of the gate/up and down launches ``metal_routed_swiglu`` makes."""
    n_pairs = t * k
    if plan.path == "nax":
        n = mo.n_items_bound(n_pairs, ra.n_experts, plan.tm)
        return [((-(-p.rows // plan.tn) * 128, n, 1), (128, 1, 1)) for p in (ra.gate, ra.down)]
    out = []
    for p, cfg in ((ra.gate, plan.gate_up), (ra.down, plan.down)):
        n = k if t == 1 and cfg.mt == 1 else mo.n_items_bound(n_pairs, ra.n_experts, cfg.mt)
        out.append(((-(-p.code_rows // (cfg.g * cfg.rb)) * n * cfg.threads, 1, 1), (cfg.threads, 1, 1)))
    return out


def bench_moe(receipt: dict) -> None:
    for model, spec in MOE.items():
        for family, q256 in RUNGS.items():
            stacks, layers = moe_layers(family, q256, spec)
            stock = stock_moe(spec, len(layers))
            for t in (1, 8, 64, 512):
                rng = np.random.default_rng(t)
                draw = lambda: np.stack([rng.choice(spec["experts"], spec["k"], replace=False) for _ in range(t)])  # noqa: E731
                routings = []
                total = distinct = 0
                while total < CYCLE_BYTES or len(routings) < 2 * len(layers):
                    ids = draw().astype(np.int32)
                    count = len(np.unique(ids))
                    total += live_bytes(layers[len(routings) % len(layers)], count)
                    distinct += count
                    routings.append(mx.array(ids))
                distinct /= len(routings)
                per_call = total / len(routings)
                x = mx.random.normal((t, spec["hidden"]), key=mx.random.key(t)).astype(mx.float16)
                plan = mo.routed_plan(layers[0], t, spec["k"])
                grids = moe_grids(layers[0], plan, t, spec["k"])
                pick = [(layers[i % len(layers)], stock[i % len(layers)], r) for i, r in enumerate(routings)]
                stock_bytes = sum(a.nbytes for w in stock[0] for a in w) * distinct / spec["experts"]
                arms = {
                    "tessera": ([lambda ra=ra, r=r: mo.metal_routed_swiglu(ra, x, r) for ra, _, r in pick], per_call),
                    "noop": ([lambda ra=ra: [noop({"x": x, **ra.gate.bind("g_"), **ra.up.bind("u_")}, *grids[0]),
                                            noop({"x": x, **ra.down.bind()}, *grids[1])] for ra, _, _ in pick], 0),
                    "stream": _stream_moe_words(layers, int(per_call)),
                    "mlx_q4": ([lambda w=w, r=r: stock_switch_glu(x.astype(mx.bfloat16), r, w) for _, w, r in pick],
                               int(stock_bytes)),
                }
                parity = {"tessera": moe_parity(*stacks[0], arms["tessera"][0][0], x, np.array(routings[0]))}
                key = f"moe {model} {family} q{q256} T{t}"
                with gpu_block(key) as gate:
                    res = time_arms(arms)
                    if t == 1:
                        res["tessera"].update(gpu_power(arms["tessera"][0]))
                add(receipt, key, gate, res, parity=parity, plan=plan.path, distinct_experts=distinct,
                    schedule=(f"gu {plan.gate_up.tag()} dn {plan.down.tag()}" if plan.gate_up else f"tm{plan.tm} tn{plan.tn}"))
            del stacks, layers, stock


def add(receipt: dict, key: str, gate: dict, arms: dict, **facts) -> None:
    t = arms.get("tessera")
    if t and t.get("gpu_W_median") and t.get("GBps"):
        t["GB_per_J"] = t["GBps"] / t["gpu_W_median"]
    receipt["blocks"][key] = {"gate": gate, "arms": arms, **facts}
    print(json.dumps({key: {n: round(a["eval_us_median"], 2) for n, a in arms.items()}}), flush=True)


def provenance() -> dict:
    src = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
           ("src/tessera/metal_kernels.py", "src/tessera/metal_ops.py", "src/tessera/metal_modules.py",
            "tools/metal_bench.py", "tests/_metal_synth.py")}
    stamp = ROOT / "COMMIT"
    return {"source_sha256": src, "commit": stamp.read_text().strip() if stamp.exists() else None,
            "mlx": mx.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "macos": platform.mac_ver()[0], "machine": platform.machine(), "device": mx.device_info(),
            "rules": {"min_rep_s": MIN_REP_S, "cycle_bytes": CYCLE_BYTES, "idle_min_pct": IDLE_MIN, "reps": REPS},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", default="dense,gather,prefill,moe")
    args = parser.parse_args()
    receipt = {"schema": "tessera.metal-bench/1", "provenance": provenance(), "blocks": {}}
    for section in args.only.split(","):
        {"dense": bench_dense, "gather": bench_gather, "prefill": bench_prefill, "moe": bench_moe}[section](receipt)
        Path(args.out).write_text(json.dumps(receipt, indent=1, default=str))
    receipt["provenance"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(args.out).write_text(json.dumps(receipt, indent=1, default=str))


if __name__ == "__main__":
    main()
