"""Two-arm gate for routing-weighted per-expert MoE Hessians (tessera#2910).

Arm A quantizes every routed expert's gate/up against the layer's shared
Hessian.  Arm B quantizes expert ``e`` against ``H_e = (1-eps) H_routed_e +
eps H_shared`` (``moe_hessian_streaming``).  Both arms run the real LDLQ
encoder (``export.encode_linears_planes``) at the same rung. The harness scores
the decoded payloads and requires equal bytes for each expert and projection.

The score is **held-out**: tokens the Hessians never saw, routed by the layer's
own router.  Three numbers per arm and rung:

* ``gate_up_err`` -- ``sum_t sum_e p_te ||(W-Wq) x_t||^2 / sum_t sum_e p_te
  ||W x_t||^2`` over gate and up: the routing-weighted output error each
  expert is served;
* ``layer_err`` -- ``||y - yq||^2 / ||y||^2`` for the layer output
  ``y = sum_e p_te down_e(silu(gate_e x) * up_e x)`` (down kept unquantized);
* ``kl`` -- mean ``KL(softmax(U y) || softmax(U yq))`` through a fixed random
  readout ``U``: a logit-delta proxy for served KL, **not** served KL.

The result is a screen (AGENTS rule 7): synthetic or small-MoE evidence for
whether a served-KL measurement against a BF16 teacher is worth taking.  The
down projection is not quantized in either arm.

``LayerData`` is the seam to a real model: its weights and a replayable
calibration and held-out source are all the gate reads.
"""
from __future__ import annotations

import argparse
import builtins
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, replace
import io
import json
import math
import os
import resource
import sys
import threading
import time

import torch

from .alphabet import E2M1_GRID
from .compensate import block_ldl, regularize_hessian
from .decode import reconstruct_unit
from .errors import GrammarError
from .export import DEFAULT_CODE, DEFAULT_LDLQ_BLOCK, DEFAULT_LDLQ_SIGMA, encode_linears_planes
from .moe_hessian_streaming import DEFAULT_EPS, _Replay, convex_eps, stream_layers
from .unit_codec import parse_unit_artifact

SCHEMA = "tessera.moe_hessian_ab.v1"
#: Rungs of the arity-1 E2M1 grid that land at 2.02 / 2.52 / 2.76 bpp.
DEFAULT_RUNGS = (320, 448, 512)
Batches = Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor]]]


@dataclass(frozen=True)
class LayerData:
    """One MoE layer: weights, and replayable calibration / held-out inputs."""

    name: str
    gate: torch.Tensor      #: [E, inter, d]
    up: torch.Tensor        #: [E, inter, d]
    down: torch.Tensor      #: [E, d, inter]
    calibration: Batches    #: yields (x [n, d], routing_weights [n, E])
    heldout: Batches
    readout: torch.Tensor   #: [V, d]


# --------------------------------------------------------------------------
# A small synthetic MoE whose experts specialise on distinct input subspaces.
# --------------------------------------------------------------------------

def synthetic_layer(name, *, seed, experts=8, width=256, inter=64, rank=24, topk=2,
                    calib_tokens=4096, heldout_tokens=4096, batch=1024, noise=0.05,
                    sharpness=4.0, vocab=512, routing="specialized") -> LayerData:
    """``routing``: ``specialized`` (each expert owns a subspace and the router
    finds it), ``uniform`` (every expert weighs every token equally -- the arms
    must tie) or ``isotropic`` (isotropic tokens, routing independent of them)."""
    if routing not in ("specialized", "uniform", "isotropic"):
        raise GrammarError(f"routing must be specialized, uniform or isotropic, got {routing!r}")
    if experts * rank > width:
        raise GrammarError(f"{experts} experts of rank {rank} do not fit in width {width}")
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(width, experts * rank, generator=g))[0]
    basis = basis.T.reshape(experts, rank, width)          # [E, rank, d], orthonormal rows

    def gaussian(*shape, scale):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().float()

    gate, up = gaussian(experts, inter, width, scale=width ** -0.5), gaussian(experts, inter, width, scale=width ** -0.5)
    down = gaussian(experts, width, inter, scale=inter ** -0.5)
    readout = gaussian(vocab, width, scale=width ** -0.5)

    def sample(count, stream_seed):
        s = torch.Generator().manual_seed(stream_seed)
        owner = torch.randint(experts, (count,), generator=s)
        z = torch.randn(count, rank, generator=s)
        if routing == "isotropic":
            x = torch.randn(count, width, generator=s)
            logit = torch.randn(count, experts, generator=s)
        else:
            x = torch.einsum("tr,trd->td", z, basis[owner]) + noise * torch.randn(count, width, generator=s)
            logit = (torch.einsum("erd,td->ter", basis, x) ** 2).sum(-1) / rank
        top = torch.topk(logit, topk, dim=1)
        p = torch.zeros(count, experts)
        p.scatter_(1, top.indices, torch.softmax(sharpness * top.values, dim=1))
        if routing == "uniform":
            p = torch.full((count, experts), 1.0 / experts)
        return x, p

    def source(count, stream_seed):
        x, p = sample(count, stream_seed)
        return lambda: ((x[i:i + batch], p[i:i + batch]) for i in range(0, count, batch))

    return LayerData(name, gate, up, down, source(calib_tokens, seed * 2 + 1),
                     source(heldout_tokens, seed * 2 + 2), readout)


# --------------------------------------------------------------------------
# Quantize one arm, score it.
# --------------------------------------------------------------------------

def _factor(H, block):
    return block_ldl(regularize_hessian(H, sigma_reg=DEFAULT_LDLQ_SIGMA), block)


def _encode_expert(layer, expert, factor, rungs, *, block, scale_refit):
    """Decode and verify each gate and up payload once per rung."""
    weights = [layer.gate[expert].bfloat16(), layer.up[expert].bfloat16()]
    out = {}
    for q256 in rungs:
        encoded = encode_linears_planes(
            weights, grid=E2M1_GRID, q256=q256, verify=False, scale_refit=scale_refit,
            ldl=[factor, factor], ldl_block=block)
        recon, sizes = [], {}
        for name, (exported, unit, forests) in zip(("gate", "up"), encoded, strict=True):
            parsed = parse_unit_artifact(exported.blob, device=layer.gate.device)
            decoded = reconstruct_unit(parsed.unit, parsed.forests, parsed.code)
            if not torch.equal(decoded, reconstruct_unit(unit, forests, DEFAULT_CODE)):
                raise GrammarError(f"{layer.name} q256 {q256} expert {expert} {name}: "
                                   "wire and encoder reconstructions differ")
            recon.append(decoded.float())
            sizes[name] = parsed.manifest.terminals[0].exact_bytes
            if sizes[name] != exported.exact_bytes:
                raise GrammarError(f"{layer.name} q256 {q256} expert {expert} {name}: "
                                   f"wire and export bytes differ ({sizes[name]} vs {exported.exact_bytes})")
        out[q256] = (*recon, sizes)
    return out


def _run_arm(layer: LayerData, eps, rungs, *, shared_factor, block, scale_refit, budget_bytes):
    """Stream the layer and encode each expert inside the sink.

    Each expert's ``H_e`` and LDL factor die when its sink call returns, so the
    factors alive at once are one, not ``E``.  ``shared_factor`` (arm A, every
    ``H_e`` is ``H_shared``) factors the layer's one Hessian once, and refuses a
    later expert whose Hessian is not that one.
    """
    experts = layer.gate.shape[0]
    done, cached = {}, {}

    def sink(_, expert, H):
        if shared_factor:
            if not cached:
                cached["H"], cached["L"] = H, _factor(H, block)
            elif not torch.equal(H, cached["H"]):
                raise GrammarError(f"expert {expert}'s Hessian is not the layer's shared one")
            factor = cached["L"]
        else:
            factor = _factor(H, block)
        done[expert] = _encode_expert(layer, expert, factor, rungs, block=block, scale_refit=scale_refit)

    with disk_write_guard() as attempts:
        receipts = stream_layers([(layer.name, layer.calibration)], width=layer.gate.shape[2],
                                 experts=experts, sink=sink, eps=eps, budget_bytes=budget_bytes)
    arm = {}
    for q256 in rungs:
        gates, ups, sizes = zip(*(done[e][q256] for e in range(experts)))
        arm[q256] = gates, ups, sizes
    return arm, receipts[layer.name], attempts


def _silu(v):
    return v * torch.sigmoid(v)


@torch.no_grad()
def _score(layer: LayerData, gate_q=None, up_q=None, temperature=None):
    """Held-out gate/up output error, layer-output error and the KL proxy."""
    num = den = out_num = out_den = kl = 0.0
    rows = count = 0
    mean = m2 = 0.0
    readout = layer.readout.double().T
    for x, p in layer.heldout():
        x, p = x.double(), p.double()
        y = torch.zeros_like(x)
        yq = torch.zeros_like(x) if temperature is not None else None
        for e in range(layer.gate.shape[0]):
            hit = torch.nonzero(p[:, e] > 0).flatten()
            if hit.numel() == 0:
                continue
            xe, w = x[hit], p[hit, e:e + 1]
            g, u = xe @ layer.gate[e].double().T, xe @ layer.up[e].double().T
            down = layer.down[e].double().T
            y[hit] += w * (_silu(g) * u) @ down
            if temperature is None:
                continue
            gq, uq = xe @ gate_q[e].double().T, xe @ up_q[e].double().T
            num += float((w * ((g - gq) ** 2).sum(1, keepdim=True)).sum() +
                         (w * ((u - uq) ** 2).sum(1, keepdim=True)).sum())
            den += float((w * (g ** 2).sum(1, keepdim=True)).sum() +
                         (w * (u ** 2).sum(1, keepdim=True)).sum())
            yq[hit] += w * (_silu(gq) * uq) @ down
        rows += x.shape[0]
        ref = y @ readout
        if temperature is None:
            # Merge batch moments with Chan's formula. Apply the sample correction once.
            if n := ref.numel():
                variance, batch_mean = torch.var_mean(ref, correction=0)
                delta = batch_mean.item() - mean
                m2 += n * variance.item() + delta * delta * count * n / (count + n)
                count += n
                mean += delta * n / count
            continue
        out_num += float(((y - yq) ** 2).sum())
        out_den += float((y ** 2).sum())
        ref, got = ref * temperature, (yq @ readout) * temperature
        kl += float((torch.softmax(ref, 1) *
                     (torch.log_softmax(ref, 1) - torch.log_softmax(got, 1))).sum())
    if rows == 0:
        raise GrammarError(f"{layer.name}: the held-out source yielded no tokens")
    if temperature is None:
        if count < 2:
            raise GrammarError(f"{layer.name}: need at least two reference logits")
        return math.sqrt(m2 / (count - 1))
    for name, norm in (("gate/up", den), ("layer", out_den)):
        if not math.isfinite(norm) or norm <= 0:
            raise GrammarError(f"{layer.name}: {name} reference norm must be finite and positive")
    scores = {"gate_up_err": num / den, "layer_err": out_num / out_den, "kl": kl / rows}
    if not all(map(math.isfinite, scores.values())):
        raise GrammarError(f"{layer.name}: non-finite held-out error")
    return scores


def _logit_temperature(layer: LayerData, target_std=2.0):
    """One scalar from the reference alone, so both arms read the same softmax."""
    std = _score(layer)
    if not math.isfinite(std) or std <= 0:
        raise GrammarError(f"{layer.name}: undefined temperature for reference logit deviation {std}")
    temperature = target_std / std
    if not math.isfinite(temperature) or temperature <= 0:
        raise GrammarError(f"{layer.name}: logit temperature must be finite and positive")
    return {"target_std": target_std, "ref_logit_std": std, "temperature": temperature}


_GUARD_LOCK = threading.Lock()
_GUARD = {"lists": [], "originals": None}


def _record(entry):
    for attempts in tuple(_GUARD["lists"]):
        attempts.append(entry)


def _install_guard():
    originals = _GUARD["originals"] = {
        "builtins.open": builtins.open, "io.open": io.open, "os.open": os.open,
        "torch.save": torch.save}

    def opened(real):
        def wrapper(file, mode="r", *a, **k):
            if set(str(mode)) & set("wax+"):
                _record(("open", str(file), str(mode)))
            return real(file, mode, *a, **k)
        return wrapper

    def os_opened(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            _record(("os.open", str(path), flags))
        return originals["os.open"](path, flags, *a, **k)

    def saved(obj, f, *a, **k):
        _record(("torch.save", str(f), None))
        return originals["torch.save"](obj, f, *a, **k)

    builtins.open = opened(originals["builtins.open"])
    io.open = opened(originals["io.open"])
    os.open, torch.save = os_opened, saved


def _remove_guard():
    originals, _GUARD["originals"] = _GUARD["originals"], None
    builtins.open, io.open = originals["builtins.open"], originals["io.open"]
    os.open, torch.save = originals["os.open"], originals["torch.save"]


@contextmanager
def disk_write_guard():
    """Record every write-mode ``open`` / ``os.open`` / ``torch.save`` inside it.

    The first context to enter installs the wrappers over ``builtins.open``,
    ``io.open``, ``os.open`` and ``torch.save``, each saved and restored on its
    own; the last to leave restores them.  Contexts may nest or overlap across
    threads, and each one's list holds the writes made between its own entry and
    exit, by any thread.  It is not a proof about other processes or about
    native writers: it covers this process's Python entry points.
    ``getrusage`` block counts ride beside it in the receipt.
    """
    attempts = []
    with _GUARD_LOCK:
        if not _GUARD["lists"]:
            _install_guard()
        _GUARD["lists"].append(attempts)
    try:
        yield attempts
    finally:
        with _GUARD_LOCK:
            _GUARD["lists"][:] = [a for a in _GUARD["lists"] if a is not attempts]   # by identity: two empty lists are equal
            if not _GUARD["lists"]:
                _remove_guard()


def _rungs(rungs):
    """Materialise ``rungs`` once: a one-shot iterator is spent after one layer."""
    rungs = tuple(rungs)
    if not rungs or any(type(q) is not int or q < 1 for q in rungs) or len(set(rungs)) != len(rungs):
        raise GrammarError(f"rungs must be a non-empty set of distinct positive integers, got {rungs!r}")
    return rungs


def run_layer(layer: LayerData, *, eps=DEFAULT_EPS, rungs=DEFAULT_RUNGS,
              block=DEFAULT_LDLQ_BLOCK, scale_refit=4, budget_bytes=None) -> dict:
    """A against B on one layer at every rung; bytes are checked equal."""
    rungs = _rungs(rungs)
    layer = replace(layer, heldout=_Replay(layer.heldout, layer.gate.shape[2], layer.gate.shape[0]))
    kl_scale = _logit_temperature(layer)
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    arms, streams = {}, {}
    for arm, arm_eps in (("A", 1.0), ("B", eps)):
        arms[arm], receipt, attempts = _run_arm(
            layer, arm_eps, rungs, shared_factor=arm == "A", block=block,
            scale_refit=scale_refit, budget_bytes=budget_bytes)
        streams[arm] = {**receipt.__dict__, "disk_write_attempts": len(attempts)}
    if streams["A"]["calibration_sha256"] != streams["B"]["calibration_sha256"]:
        raise GrammarError(f"{layer.name}: calibration is not replayable across arms")
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    rows = []
    for q256 in rungs:
        for expert, (a, b) in enumerate(zip(arms["A"][q256][2], arms["B"][q256][2], strict=True)):
            for name, size in a.items():
                if size != b[name]:
                    raise GrammarError(f"{layer.name} q256 {q256} expert {expert} {name}: "
                                       f"arm bytes differ ({size} vs {b[name]})")
        row = {"q256": q256}
        for arm in ("A", "B"):
            gate_q, up_q, sizes = arms[arm][q256]
            row[arm] = _score(layer, gate_q, up_q, kl_scale["temperature"])
            row[arm]["unit_bytes"] = sizes
            row[arm]["bytes"] = sum(sum(unit.values()) for unit in sizes)
        row["bpp"] = 8 * row["A"]["bytes"] / (layer.gate.numel() + layer.up.numel())
        row["B_over_A"] = {k: row["B"][k] / row["A"][k] if row["A"][k] else None
                           for k in ("gate_up_err", "layer_err", "kl")}
        rows.append(row)
    return {"layer": layer.name, "eps": eps, "rungs": rows, "stream": streams,
            "heldout_sha256": layer.heldout.digest, "kl_scale": kl_scale,
            "ru_oublock_delta": ru1.ru_oublock - ru0.ru_oublock, "ru_maxrss_after_encode": ru1.ru_maxrss,
            "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def run_ab(layers: Iterable[LayerData], *, rungs=DEFAULT_RUNGS, **kwargs) -> dict:
    """The gate: every layer, every rung.  ``B_wins`` needs B strictly below A on
    ``gate_up_err`` and ``kl`` at every rung of every layer, and refuses to be
    true over no rows: at least one layer, and every requested ``(layer, rung)``
    row present."""
    rungs = _rungs(rungs)
    reports = [run_layer(layer, rungs=rungs, **kwargs) for layer in layers]
    if not reports:
        raise GrammarError("no layers: an A/B over nothing has no verdict")
    for report in reports:
        if tuple(r["q256"] for r in report["rungs"]) != rungs:
            raise GrammarError(f"{report['layer']}: rows {[r['q256'] for r in report['rungs']]} "
                               f"are not the requested rungs {list(rungs)}")
    wins = all(r["B"][k] < r["A"][k] for rep in reports for r in rep["rungs"]
               for k in ("gate_up_err", "kl"))
    return {"schema": SCHEMA, "label": "screen: held-out layer error and a logit-KL proxy; "
            "not served KL against a BF16 teacher", "layers": reports, "B_wins": wins}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--inter", type=int, default=64)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--heldout-tokens", type=int, default=4096)
    ap.add_argument("--routing", default="specialized")
    ap.add_argument("--eps", type=float, default=None, help="blend fraction (default 0.01)")
    ap.add_argument("--token-eps", type=float, default=None,
                    help="ExLlamaV3 --moe_affinity_eps; converted with convex_eps")
    ap.add_argument("--rungs", default=",".join(map(str, DEFAULT_RUNGS)))
    ap.add_argument("--budget-bytes", type=int, default=None)
    ap.add_argument("--scale-refit", type=int, default=4)
    ap.add_argument("--out", required=True, help="JSON verdict file")
    args = ap.parse_args(argv)
    if args.eps is not None and args.token_eps is not None:
        raise GrammarError("pass --eps or --token-eps, not both")
    eps = DEFAULT_EPS if args.eps is None and args.token_eps is None else (
        args.eps if args.eps is not None else convex_eps(args.token_eps))
    if args.layers < 1:
        raise GrammarError("--layers must be at least 1")
    layers = (synthetic_layer(
        f"synthetic-{args.routing}-{i}", seed=args.seed + i, experts=args.experts,
        width=args.width, inter=args.inter, rank=args.rank, topk=args.topk,
        calib_tokens=args.calib_tokens, heldout_tokens=args.heldout_tokens,
        routing=args.routing) for i in range(args.layers))
    started = time.time()
    report = run_ab(layers, eps=eps, rungs=tuple(int(r) for r in args.rungs.split(",") if r.strip()),
                    budget_bytes=args.budget_bytes, scale_refit=args.scale_refit)
    report["seconds"] = round(time.time() - started, 1)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({"B_wins": report["B_wins"], "out": args.out}))
    return 0 if report["B_wins"] or args.routing != "specialized" else 1


if __name__ == "__main__":
    sys.exit(main())
