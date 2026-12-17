#!/usr/bin/env python3
"""Screen refits or scale grids for explicit units. Compare two completed screens.

Use --config with a JSON object. Keys use underscores in place of CLI hyphens.
Supply body rates in q256 or scale-grid targets in bits per weight.
Select units (tensor names) or experts, for example
[{"expert":"E1","projections":{"w1":"a.weight","w3":"b.weight","w2":"c.weight"}}].
A screen owns its process while it counts calls at encoder boundaries.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import socket
import sys
from threading import Lock
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tessera import checkpoint_files as files, producer_authority, source_descriptor as stock
from tessera import resident_pricing as price, table_plan
from tessera.errors import TesseraError

SCHEMA = "tessera.gate_c_pilot.v1"
REFIT, GRID = "refit-screen", "scale-grid-screen"
LOSSES = ("h_error", "output_loss")
HASHES = ("framed_sha256", "stripped_sha256", "decoded_sha256")
EVIDENCE = (*HASHES, "h_sha256", "factor_sha256", "scales", "codes_sha256", "body_sha256", "verified")
PHASES = ("h_verify", "factor_build", "initial_lut", "importance", "feedback", "viterbi",
          "swap", "encode", "framing", "decode_verify", "hash", "quality", "write")
PILOT_NS = 300 * 10**9
FAMILY = "TESSERA_NVFP4"
FP8 = "TESSERA_FP8"
GIB = 1 << 30


def _scale_q256(k, grid, cols):
    if grid == "E4M3":
        return 32 * 256 // cols if k is None else 8 * 256 // k
    return 4 * 256 // k


def _fp8_arm(k):
    return "channel" if k is None else f"k{k}-mx"


def ratio(value, base):
    return None if value is None or not base else value / base


def scorer(weight, h, hout):
    """Keep the FP64 denominators and the original, unregularized H across rates."""
    w = weight.double()
    h = h.to(w)
    d = None if hout is None else hout.to(w)

    def energy(x):
        return ((x @ h) * x).sum(1)

    denom = energy(w)
    norm, total = float(w.norm()), float(denom.sum())
    weighted = None if d is None else float(d @ denom)

    def quality(decoded):
        error = decoded.double() - w
        numer = energy(error)
        return dict(mse=float(error.square().mean()), relative_frobenius=ratio(float(error.norm()), norm),
                    h_error=ratio(float(numer.sum()), total),
                    output_loss=None if d is None else ratio(float(d @ numer), weighted))

    return quality


def paired(row, control):
    return {k: dict(delta=None if v is None or control[k] is None else v - control[k],
                    ratio=ratio(v, control[k]))
            for k, v in row.items() if k in (*LOSSES, "mse", "relative_frobenius",
                                              "exact_bytes", "stripped_bytes", "bpp")}


def loss_verdict(pairs, limit, weighted=True):
    """Apply the same relative limit to every available required loss."""
    changes = [pair[key] for pair in pairs for key in (LOSSES if weighted else LOSSES[:1])]
    undefined = any(c["ratio"] is None and c["delta"] != 0 for c in changes)
    worst = None if undefined else max((0. if c["ratio"] is None else c["ratio"] - 1
                                         for c in changes), default=None)
    return dict(worst_regression=worst, accepted=limit is not None and worst is not None and worst <= limit)


def _index(receipt):
    if (not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA
            or receipt.get("command") not in (REFIT, GRID) or receipt.get("complete") is not True
            or not isinstance(receipt.get("rows"), list) or not receipt["rows"]
            or not isinstance(receipt.get("settings"), dict)
            or receipt.get("exactness_passed") is False or receipt["settings"].get("verify") is False):
        raise ValueError("expected a complete Gate C screen")
    settings = receipt["settings"]
    if receipt["command"] == GRID and bool(settings.get("rates")) == bool(settings.get("target_bpps")):
        raise ValueError("expected one set of rates or target_bpps")
    result = {}
    for r in receipt["rows"]:
        if (not isinstance(r, dict) or type(r.get("q256")) is not int
                or any(not isinstance(r.get(k), str) or not r[k] for k in ("expert", "projection", "unit", "arm"))):
            raise ValueError("invalid screen row")
        key = (r["unit"], r.get("target_q256"), r["q256"], r["arm"])
        if receipt["command"] == GRID:
            target = r.get("target_q256")
            recipe = r["identity"]["recipe"]
            grid = settings.get("grid")
            widths = settings.get("scale_group_ks") or ()
            if grid == "E4M3":
                k = r.get("scale_group_k")
                cols = r["identity"]["source"]["shape"][1]
                if type(cols) is not int or cols <= 0:
                    raise ValueError(f"E4M3 columns must be a positive integer, got {cols!r}")
                if k is None:
                    valid = recipe.get("plane") == "channel" and "scale_group_k" not in recipe
                else:
                    valid = (recipe.get("plane") == "mx" and type(k) is int and k in price.MX_SCALE_GROUP_KS
                             and k in widths and cols % k == 0 and type(recipe.get("scale_group_k")) is int
                             and k == recipe["scale_group_k"])
                valid = (valid and "scale_group_k" in r and recipe.get("grid") == grid and r["arm"] == _fp8_arm(k)
                         and r.get("scale_grid") is None and "scale_grid" not in recipe)
            else:
                k, cols = r.get("half_weights"), None
                valid = (type(k) is int and k in price.SCALE_GROUP_KS and k in widths
                         and k == recipe.get("scale_group_k") and r.get("scale_grid") == recipe.get("scale_grid")
                         and r["arm"] == f"k{k}-{r['scale_grid']}")
            if (not valid or type(target) is not int or target != r["q256"] + _scale_q256(k, grid, cols)
                    or r.get("target_bpp") != target / 256
                    or (r["q256"] not in settings["rates"] if settings.get("rates")
                        else target / 256 not in settings["target_bpps"])):
                raise ValueError(f"inconsistent scale grid or target for {key}")
        if key in result or r["verified"] is not True:
            raise ValueError(f"duplicate or unverified row {key}")
        ident = r["identity"]
        cal = ident["calibration"]
        if (ident["unit"] != r["unit"] or ident["recipe"]["q256"] != r["q256"]
                or cal["hessian"]["sha256"] != r["h_sha256"]):
            raise ValueError(f"inconsistent unit, rate or Hessian for {key}")
        digests = [ident["source"]["sha256"], cal["hessian"]["sha256"], *(r[k] for k in HASHES)]
        if "hout_diag" in cal:
            digests.append(cal["hout_diag"]["sha256"])
        if r["source_planes_sha256"] is not None:
            digests.append(r["source_planes_sha256"])
        if any(not isinstance(d, str) or not re.fullmatch("[a-f0-9]{64}", d) for d in digests):
            raise ValueError(f"invalid input or result digest for {key}")
        result[key] = r
    return result


def compare(a, b):
    """Compare B to A. Device and host details may differ."""
    left, right = _index(a), _index(b)
    if a["command"] != b["command"] or a["settings"] != b["settings"] or left.keys() != right.keys():
        raise ValueError("incompatible screens, settings or unit/rate/arm keys")
    rows, mismatches = [], []
    for key, x in left.items():
        y = right[key]
        if (any(x[f] != y[f] for f in ("expert", "projection", "source_planes_sha256")) or
                any(x["identity"][f] != y["identity"][f] for f in ("source", "calibration", "recipe"))):
            raise ValueError(f"different source, calibration or recipe for {key}")
        labels = {k: x[k] for k in ("expert", "projection", "unit", "q256", "arm")}
        if "target_q256" in x:
            labels["target_q256"] = x["target_q256"]
        different = [k for k in HASHES if x[k] != y[k]]
        if different:
            mismatches.append(dict(labels, fields=different))
        deltas = {k + "_delta": None if x[k] is None or y[k] is None else y[k] - x[k] for k in LOSSES}
        rows.append(dict(labels, **{k + "_match": k not in different for k in HASHES}, **deltas,
                         byte_delta=y["exact_bytes"] - x["exact_bytes"],
                         stripped_byte_delta=y["stripped_bytes"] - x["stripped_bytes"],
                         wall_ratio=ratio(y["profile"]["wall_ms"], x["profile"]["wall_ms"])))
    blobs = all(r["framed_sha256_match"] and r["stripped_sha256_match"] for r in rows)
    decoded = all(r["decoded_sha256_match"] for r in rows)
    summary = dict(all_blobs_bit_identical=blobs, all_decoded_bits_identical=decoded,
                   mismatch_count=len(mismatches), mismatches=mismatches,
                   silent_reassignment_allowed=blobs and decoded)
    return dict(schema="tessera.gate_c_comparison.v1", command="compare", rows=rows, summary=summary)


def _weight_reader(path):
    from safetensors import safe_open
    path = Path(path)
    root = path if path.is_dir() else path.parent
    if path.is_dir():
        inventory = files.source_inventory(path)
    else:
        if path.suffix != ".safetensors":
            raise ValueError("checkpoint must name a safetensors file or a checkpoint directory")
        inventory = dict.fromkeys(files.tensor_names(path), path.name)
    config = root / "config.json"
    metadata = files.read_serving_manifest(config) if config.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint config must be a JSON object")
    quant = metadata.get("quantization_config")
    if quant is not None and not isinstance(quant, dict):
        raise ValueError("quantization_config must be a JSON object or null")

    def read(key):
        with safe_open(root / inventory[key], framework="pt", device="cpu") as handle:
            slab = handle.get_slice(key)
            return handle.get_tensor(key), slab.get_dtype(), slab.get_shape()

    def weight(name):
        raw, dtype, shape = read(name)
        other = stock.classify_scale_companion(name, inventory)
        scale, sdtype, sshape = read(other) if other else (None, None, None)
        spec = stock.SourceWeightDescriptor.from_headers(quant, dtype, shape, sdtype, sshape)
        digest = stock.source_plane_digest(raw, scale, spec) if other else None
        return stock.read_source_weight(raw, scale, spec), digest

    return weight


def _diagonals(cfg, names, check):
    import torch
    from tessera import export
    from tessera.activation_source import _HOUT_DTYPES, _hout_file, _read_range

    path, pin, index = (cfg.get(k) for k in ("hout_diags", "hout_diags_sha256", "hout_diags_index"))
    if path is None:
        if pin is not None or index is not None:
            raise ValueError("hout_diags pin or index requires hout_diags")
        return None, None
    if index is not None:
        index = files.read_serving_manifest(index)
    subset = export.load_hout_diags_subset(path, names, index=index, expected_file_sha256=pin)
    if not check:
        return subset, None
    # Hash and read the oracle through one held regular file. Never reopen a checked path.
    full = {}
    with _hout_file(path) as (held, prefix, header, entries, _):
        held.read(expected=pin or index["file_sha256"])
        for name in names:
            lo, hi = entries[name]["data_offsets"]
            data = _read_range(held, len(prefix) + len(header) + lo, hi - lo)
            full[name] = torch.frombuffer(bytearray(data), dtype=_HOUT_DTYPES[entries[name]["dtype"]])
    return subset, full


class Profile:
    """One synchronized batch at one rate. Host phases include the nested factor build."""

    def __init__(self, device, size):
        import torch
        self.device = device
        self.cuda = torch.cuda if device.type == "cuda" else None
        if self.cuda:
            self.cuda.reset_peak_memory_stats(device)
        self.values = dict.fromkeys((name + "_ms" for name in PHASES), None)
        self.values.update(active_batch_size=size, peak_alloc_bytes=None, peak_reserved_bytes=None)
        self.events = []
        self.start = perf_counter_ns()

    @contextmanager
    def phase(self, name):
        key = name + "_ms"
        if self.cuda:
            first, last = (self.cuda.Event(enable_timing=True) for _ in range(2))
            first.record()
            self.events.append((key, first, last))
        start = perf_counter_ns()
        try:
            yield
        finally:
            self.values[key] = (self.values[key] or 0) + (perf_counter_ns() - start) / 1e6
            if self.cuda:
                last.record()

    def finish(self):
        if self.cuda:
            self.cuda.synchronize(self.device)
            self.values.update(peak_alloc_bytes=self.cuda.max_memory_allocated(self.device),
                               peak_reserved_bytes=self.cuda.max_memory_reserved(self.device))
        self.values["wall_ms"] = (perf_counter_ns() - self.start) / 1e6

    def report(self):
        if self.cuda and "device_ms" not in self.values:
            device = Counter()
            for key, a, b in self.events:
                device[key] += a.elapsed_time(b)
            self.values["device_ms"] = dict(device)
        return self.values


@contextmanager
def _measure(source, counts):
    """Observe real calls, including fallback work. Keep the raw H for scoring only."""
    from tessera import cached_unit, compensate, container, encode, linear_encoding, shared_alphabet
    from tessera.hessian_capture import REFERENCE_OWNER_TYPES

    owner = source.hessians
    sample = SimpleNamespace(raw={}, profile=None)
    for key in ("physical_h_reads", "source_read_bytes", "importance_score_builds"):
        counts.setdefault(key, 0)
    lock = Lock()
    with ExitStack() as stack:
        def wrap(module, attr, counter, phase=None):
            original = getattr(module, attr)

            def observed(*args, **kwargs):
                with lock:
                    counts[counter] += 1
                with sample.profile.phase(phase) if phase else nullcontext():
                    return original(*args, **kwargs)

            stack.enter_context(patch.object(module, attr, observed))

        def sha(data=b""):
            if isinstance(data, bytes) and data.startswith(container.MAGIC):
                with lock:
                    counts["wire_hashes"] += 1
            return hashlib.sha256(data)

        wrap(compensate, "block_ldl", "factor_builds", "factor_build")
        wrap(encode, "_initial_lut_steps", "initial_lut_fits")
        wrap(linear_encoding, "column_importance_tensor", "importance_score_builds")
        for module in (container, cached_unit, shared_alphabet):
            wrap(module, "parse", "wire_parses")
        for module in (container, cached_unit):
            stack.enter_context(patch.object(module, "hashlib", SimpleNamespace(sha256=sha)))
        if isinstance(owner, REFERENCE_OWNER_TYPES):
            read = owner._read_and_verify

            def capture(name):
                h, digest = read(name)
                sample.raw[digest] = h
                return h, digest

            def consumption():
                receipt = owner.receipt()
                children = receipt.get("references", [receipt])
                return Counter(physical_h_reads=sum(r["loaded_entries"] for r in children),
                               source_read_bytes=sum(r["source_read_bytes"] for r in children))

            before = consumption()
            stack.enter_context(patch.object(owner, "_read_and_verify", capture))
        yield sample
        if isinstance(owner, REFERENCE_OWNER_TYPES):
            counts.update(consumption() - before)


def _sha(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def decode_wire(accepted, device):
    from tessera import cached_unit, decode
    parsed = cached_unit.parse_accepted_unit(accepted, device)
    return decode.reconstruct_unit(parsed.unit, parsed.forests, parsed.code).float().contiguous()


def _observe(encoded, ident, reuse, device, profile, grid_screen):
    import torch
    from tessera import cached_unit, shared_alphabet
    wire, unit, _ = encoded
    blob = wire.blob
    observation = wire.observed_wire if reuse else None
    if reuse and observation is None:
        raise ValueError("verified batch did not supply ObservedWire")
    with profile.phase("framing"):
        record = cached_unit.make_unit_record(blob, ident, filename="unit.wire", observed_wire=observation)
        stripped, _, _ = shared_alphabet.strip_shared_alphabet(blob, observed_wire=observation)
    with profile.phase("decode_verify"):
        accepted = cached_unit.verify_cached_unit(blob, record, ident, observed_wire=observation)
        decoded = decode_wire(accepted, device)
    m = accepted.manifest
    with profile.phase("hash"):
        scales = {k: _sha(getattr(unit, k)) for k in ("scale_lut", "scale_refine", "scale_base", "scale_rows")
                  if getattr(unit, k) is not None}
        scales["scale_global"] = float(unit.scale_global).hex()
        host = decoded.cpu()
        evidence = dict(h_sha256=ident["calibration"]["hessian"]["sha256"], scales=scales,
                        codes_sha256=_sha(unit.codes), body_sha256=_sha(unit.body_bits),
                        framed_sha256=record["blob_sha256"], stripped_sha256=hashlib.sha256(stripped).hexdigest(),
                        decoded_sha256=_sha(host.view(torch.int32)), verified=True)
    if grid_screen:
        g = m.geometry
        grid = ident["recipe"]["grid"]
        fp8 = grid == "E4M3"
        k = ident["recipe"].get("scale_group_k")
        if fp8:
            evidence["scale_group_k"] = k
        resident = price.routed_window_unit_resident_bytes(
            FP8 if fp8 else FAMILY, g.rows, g.columns, m.rates, window_bits=m.window_bits,
            tile_rows=price.NATIVE_TILE_ROWS, half=g.half_weights, scale_group_k=k if fp8 else None)
        q = ident["recipe"]["q256"]
        target = q + _scale_q256(k, grid, g.columns)
        evidence.update(target_q256=target, target_bpp=target / 256, body_bpp=q / 256,
                        scale_bpp=(target - q) / 256, resident_bytes=resident)
    return host, dict(evidence, exact_bytes=wire.exact_bytes, bpp=float(wire.bpp),
                      framed_bytes=len(blob), stripped_bytes=len(stripped), schema_minor=m.schema_minor,
                      half_weights=m.geometry.half_weights, scale_grid=m.scale_grid, max_span=m.max_span)


@dataclass
class Unit:
    expert: str
    projection: str
    name: str
    weight: object
    planes: str | None
    source: dict


@dataclass
class _Sample:
    row: dict
    decoded: object
    profile: Profile
    weight: object
    h: object
    hout: object


def _groups(units, size):
    """Join adjacent, same-shape units without changing the specified order."""
    batch = []
    for unit in units:
        if batch and (len(batch) == size or unit.weight.shape != batch[0].weight.shape):
            yield batch
            batch = []
        batch.append(unit)
    if batch:
        yield batch


def _derive(weight, name, unit, grid, q256, **options):
    from tessera.cached_unit import encoding_input_identity
    return encoding_input_identity(weight, name, grid, q256, **options)


def _body_rate(cfg, point, k, cols=None):
    q = point if cfg.rates else point - _scale_q256(k, cfg.grid, cols)
    lo, hi = (256, 2048) if cfg.grid == "E4M3" else (128, 1024)
    if not lo <= q <= hi:
        raise ValueError(f"body q256 {q} outside {lo}..{hi} for K={k}")
    return q


def _rates(cfg, k, cols=None):
    return [_body_rate(cfg, point, k, cols) for point in cfg.rates or cfg.target_q256]


def _encode_arm(cfg, units, base, grid, scales, counts, fresh, full, deadline):
    from tessera import cached_unit, export
    from tessera.hessian_capture import REFERENCE_OWNER_TYPES
    from tessera.wire_recipes import _recipe_kwargs

    source = replace(base)
    identity = cached_unit.CachedUnitIdentity(_derive, source)
    reference = isinstance(source.hessians, REFERENCE_OWNER_TYPES)
    verify = cfg.verify
    k = scales.get("scale_group_k")
    pending = []
    with _measure(source, counts) as meter:
        for batch in _groups(units, 1 if fresh else cfg.batch_size):
            weights = [u.weight for u in batch]
            names = [u.name + ".weight" for u in batch]
            device = weights[0].device
            rates = _rates(cfg, k, weights[0].shape[1])
            prepared = None
            for q in rates:
                recipe = export.served_recipe(grid, q, scale_group_k=k)
                profile = meter.profile = Profile(device, len(batch))
                if fresh or prepared is None:
                    with profile.phase("h_verify"):
                        if fresh:
                            name = batch[0].name
                            plain = replace(base, hessians={name: base.hessians[name]},
                                            hout_diags=None if full is None else {name: full[name]})
                            identity = cached_unit.CachedUnitIdentity(_derive, plain)
                        activation = plain if fresh else source
                        per_unit = [activation.for_unit(name, w.shape[1], device, scale_plane=recipe.scale_plane)
                                    for name, w in zip(names, weights)]
                    with profile.phase("hash"):
                        factors = [_sha(item["ldl"]) for item in per_unit]
                    if not fresh:
                        prepared = {}
                        if cfg.grid != "E4M3":
                            with profile.phase("initial_lut"):
                                prepared["initial_lut_scales"] = export.prepare_initial_lut_scales(
                                    weights, grid=grid, scale_group_k=k, scale_grid=scales.get("scale_grid"))
                        if any(q256 * grid.arity % 256 for q256 in rates):
                            with profile.phase("importance"):
                                prepared["column_importance"] = export.prepare_column_importance_scores(
                                    weights, per_unit=per_unit)
                with profile.phase("hash"):
                    ids = [identity(u.weight, u.name, None, grid, q,
                                    source_identity=None if fresh else u.source, **scales) for u in batch]
                options = dict(grid=grid, q256=q, verify=verify, **_recipe_kwargs(recipe), **scales)
                with profile.phase("encode"):
                    if fresh:
                        encoded = [export.encode_linear_planes(weights[0], name=names[0], **per_unit[0], **options)]
                    else:
                        encoded = export.encode_linears_planes(weights, names=names, per_unit=per_unit,
                                                               **prepared, **options)
                for u, ident, factor, item, output in zip(batch, ids, factors, per_unit, encoded, strict=True):
                    host, row = _observe(output, ident, verify and not fresh, device, profile, cfg.command == GRID)
                    row.update(unit=u.name, expert=u.expert, projection=u.projection, q256=q, identity=ident,
                               scale_refit=scales["scale_refit"], source_planes_sha256=u.planes, factor_sha256=factor)
                    h = None if fresh else (meter.raw[row["h_sha256"]] if reference else source.hessians[u.name])
                    pending.append(_Sample(row, host, profile, u.weight, h, item.get("row_weight")))
                profile.finish()
                if deadline is not None and perf_counter_ns() >= deadline:
                    return pending
    return pending


def _score_arm(pending):
    """Score the exact FP32 host copies that supplied the bit digests."""
    import torch

    groups = {}
    for sample in pending:
        row = sample.row
        groups.setdefault(row["h_sha256"], {}).setdefault(row["unit"], []).append(sample)
    for group in groups.values():
        h = None
        for rates in group.values():
            score = None
            for sample in rates:
                device = sample.weight.device
                with sample.profile.phase("quality"):
                    if h is None:
                        h = sample.h.to(device=device, dtype=torch.float64)
                    if score is None:
                        score = scorer(sample.weight, h, sample.hout)
                    sample.row.update(score(sample.decoded.to(device)))
            del score
        del h


def _run_arm(cfg, units, base, grid, scales, counts, *, fresh=False, full=None, deadline=None):
    import torch

    device = units[0].weight.device
    if device.type == "cuda":
        # Start every arm without idle blocks from the previous encode or FP64 scoring.
        torch.cuda.empty_cache()
    pending = _encode_arm(cfg, units, base, grid, scales, counts, fresh, full, deadline)
    if not fresh:
        _score_arm(pending)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for sample in pending:
        sample.row["profile"] = sample.profile.report()
        yield sample.row, sample.decoded


def _proof(row, decoded, original):
    oracle, expected = original
    mismatches = [k for k in (*EVIDENCE, "identity") if row[k] != oracle[k]]
    return dict(passed=not mismatches, mismatches=mismatches,
                max_abs_diff=float((decoded - expected).abs().max()),
                oracle={k: oracle[k] for k in (*EVIDENCE, "profile")})


def _producer(device):
    import torch
    from tessera import cached_unit, export
    gpu = device.type == "cuda"
    mm = torch.backends.cuda.matmul
    return dict(hostname=socket.gethostname(), device=str(device),
                device_name=torch.cuda.get_device_name(device) if gpu else platform.machine(),
                backend=("rocm" if torch.version.hip else "cuda") if gpu else "cpu",
                torch_version=torch.__version__, cuda_version=torch.version.cuda, hip_version=torch.version.hip,
                math_mode=dict(matmul_allow_tf32=mm.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                               fp16_reduced_precision=mm.allow_fp16_reduced_precision_reduction,
                               bf16_reduced_precision=mm.allow_bf16_reduced_precision_reduction),
                encoder_fixture_id=export.encoder_fixture_id().hex(),
                encoder_source_sha256=cached_unit.encoder_source_sha256(), warmup_separated=False)


def _arms(cfg, i):
    if cfg.command == REFIT:
        control, *alternatives = cfg.refits
        if i % 2:
            alternatives.reverse()
        for refit in (control, *alternatives):
            yield f"refit-{refit}", dict(scale_refit=refit, scale_grid=cfg.scale_grid,
                                          scale_group_k=cfg.scale_group_k)
    elif cfg.grid == "E4M3":
        for k in (None, *cfg.scale_group_ks):
            yield _fp8_arm(k), dict(scale_refit=cfg.scale_refit, scale_group_k=k)
    else:
        cells = [(k, g) for k in cfg.scale_group_ks for g in cfg.scale_grids]
        cells.remove((16, "ue4m3"))
        for k, g in [(16, "ue4m3"), *cells]:
            yield f"k{k}-{g}", dict(scale_refit=cfg.scale_refit, scale_grid=g, scale_group_k=k)


def _projection(spec):
    if isinstance(spec, str):
        spec = (json.loads(spec, object_pairs_hook=files.unique_json_pairs)
                if spec.lstrip().startswith("{") else files.read_serving_manifest(spec))
    defaults = dict(fixed_resident_bytes=0, budget_gib=None, backend="cuda", projections=None, table_classes=1)
    if not isinstance(spec, dict) or spec.keys() - defaults.keys() - {"routed_layers", "experts_per_layer"}:
        raise ValueError("invalid resident_projection object or fields")
    spec = defaults | spec
    for key in ("routed_layers", "experts_per_layer", "table_classes", "fixed_resident_bytes"):
        if type(spec.get(key)) is not int or spec[key] < (0 if key == "fixed_resident_bytes" else 1):
            raise ValueError(f"invalid resident_projection {key}")
    if spec["table_classes"] > spec["experts_per_layer"]:
        raise ValueError("table_classes exceeds experts_per_layer")
    budget = spec["budget_gib"]
    if budget is not None and (type(budget) not in (float, int) or not math.isfinite(budget) or budget <= 0):
        raise ValueError("budget_gib must be positive and finite")
    price.require_resident_pricing_backend(spec["backend"], allow_rdna=True)
    shapes = spec["projections"]
    if shapes is not None and (not isinstance(shapes, dict) or shapes.keys() != set(price.ROUTED_LUT_PROJECTIONS)
                               or any(not isinstance(s, list) or len(s) != 2 or any(type(d) is not int or d < 1 for d in s)
                                      for s in shapes.values())):
        raise ValueError("projections must give [rows, cols] for gate_proj, up_proj and down_proj")
    return spec


def _shapes(units, expected):
    aliases = dict(zip(("w1", "w3", "w2"), price.ROUTED_LUT_PROJECTIONS))
    groups = {}
    for unit in units:
        prefix, _, label = unit.projection.removesuffix(".weight").rpartition(".")
        shapes = groups.setdefault(prefix, {})
        name = aliases.get(label, label)
        if name in shapes:
            raise ValueError(f"duplicate projection {name}")
        shapes[name] = list(unit.weight.shape)
    if any(s.keys() != set(price.ROUTED_LUT_PROJECTIONS) for s in groups.values()):
        raise ValueError("each expert needs gate_proj, up_proj and down_proj for resident projection")
    expected = expected or next(iter(groups.values()))
    if any(s != expected for s in groups.values()):
        raise ValueError("projection shapes disagree across experts")
    return expected


def _project(cfg, spec, point, k, *, baseline=False):
    from tessera.grammar import bresenham_rate_schedule, root_from_q256

    experts, count = spec["experts_per_layer"], spec["table_classes"]
    fp8 = cfg.grid == "E4M3"
    family = FP8 if fp8 else FAMILY
    width = (None if fp8 else 16) if baseline else k
    # Each class holds a distinct table per projection. Only equality matters to the bank plan.
    classes = [dict(start=i * experts // count, end=(i + 1) * experts // count) for i in range(count)]
    layouts = []
    for name, (rows, cols) in spec["projections"].items():
        q = _body_rate(cfg, point, k, cols)
        rates = bresenham_rate_schedule(root_from_q256(q if fp8 else q * 2), cols, 8)
        for i, span in enumerate(classes):
            key = hashlib.sha256(f"{name}/{i}".encode()).hexdigest()
            layouts.extend(dict(rows=rows, cols=cols, rates=rates, projection=name, expert=e,
                                group="w2" if name == "down_proj" else "w13", table_sha256=key,
                                window_bits=price.NATIVE_WINDOW_BITS, half=16 if fp8 else width,
                                scale_group_k=width if fp8 else None)
                           for e in range(span["start"], span["end"]))
    backend = spec["backend"]
    if backend == "cuda":
        stack = price.lut_stack_resident_bytes(
            family, experts, layouts, tile_rows=price.NATIVE_TILE_ROWS, table_element_bytes=1,
            table_plan=table_plan.routed_table_bank_plan if fp8 else table_plan.routed_table_plan,
            expert_classes=classes)
    else:
        stack = price.rdna_routed_stack_resident_bytes(
            family, experts, layouts, backend=backend,
            table_plan=table_plan.rdna_routed_table_plan if fp8 else table_plan.rdna_table_bank_plan)
    return sum(stack) * spec["routed_layers"]


def _projection_points(cfg, spec):
    points = {}
    fp8 = cfg.grid == "E4M3"
    baseline = "channel" if fp8 else "k16"
    for k in (None, *cfg.scale_group_ks) if fp8 else cfg.scale_group_ks:
        saved = None
        for value in cfg.rates or cfg.target_q256:
            routed = _project(cfg, spec, value, k)
            total = routed + spec["fixed_resident_bytes"]
            if saved is None:
                # Change only K. Body bytes and table ownership cancel, including at mixed rates.
                saved = 0 if k in (None, 16) else _project(cfg, spec, value, k, baseline=True) - routed
            point = points[k, value] = dict(routed_resident_bytes=routed, routed_resident_gib=routed / GIB,
                                            total_resident_bytes=total, total_resident_gib=total / GIB)
            point[f"scale_bytes_saved_vs_{baseline}"] = saved
            point[f"scale_gib_saved_vs_{baseline}"] = saved / GIB
            if (budget := spec["budget_gib"]) is not None:
                point.update(budget_gib=budget, headroom_gib=budget - total / GIB, fits_budget=total <= budget * GIB)
    return points


def _summary(cfg, rows, complete, exact, projections):
    control = next(_arms(cfg, 0))[0]
    arms = {}
    for arm, _ in _arms(cfg, 0):
        selected = [r for r in rows if r["arm"] == arm]
        if not selected:
            continue
        verdict = loss_verdict([r["paired"] for r in selected], cfg.max_loss_regression,
                               cfg.hout_diags is not None)
        size = sum(r["exact_bytes"] for r in selected)
        params = sum(math.prod(r["identity"]["source"]["shape"]) for r in selected)
        spans = [r["max_span"] for r in selected if r["max_span"] is not None]
        cell = {k: selected[0][k] for k in ("scale_refit", "scale_grid", "half_weights")}
        if cfg.grid == "E4M3":
            cell["scale_group_k"] = selected[0]["scale_group_k"]
        arms[arm] = dict(verdict, **cell, max_span=max(spans, default=None), units_rates=len(selected),
                         exact_bytes=size, bpp=8 * size / params,
                         stripped_bytes=sum(r["stripped_bytes"] for r in selected),
                         wall_ms=sum(r["profile"]["wall_ms"] / r["profile"]["active_batch_size"] for r in selected))
        if cfg.command == GRID:
            points = {}
            for r in selected:
                q = r["q256"]
                pair = q, r["target_q256"]
                if pair not in points:
                    fields = ("q256", "target_q256", "target_bpp", "body_bpp", "scale_bpp")
                    points[pair] = {key: r[key] for key in fields}
                    k = r.get("scale_group_k", r["half_weights"])
                    points[pair].update(projections.get((k, q if cfg.rates else r["target_q256"]), {}))
            arms[arm]["points"] = list(points.values())
    if not complete:
        decision = "keep_4_incomplete"
    elif not cfg.verify or exact is False:
        decision = "keep_4_verification_failed"
    elif cfg.command == GRID:
        decision = "scale_grid_screen_only"
    elif cfg.max_loss_regression is None:
        decision = "keep_4_no_acceptance_limit"
    elif exact is None:
        decision = "keep_4_exactness_unchecked"
    else:
        decision = "accept_for_review" if any(v["accepted"] for a, v in arms.items() if a != control) else "keep_4"
    return dict(decision=decision, arms=arms, max_loss_regression=cfg.max_loss_regression,
                accepted=[a for a, v in arms.items() if a != control and v["accepted"] and decision == "accept_for_review"])


def screen(cfg):
    import torch
    from tessera import export, tensor_digest
    from tessera.alphabet import grid_for_name
    from tessera.hessian_capture import REFERENCE_OWNER_TYPES

    start = perf_counter_ns()
    grid = grid_for_name(cfg.grid)
    point_key = "q256" if cfg.rates else "target_q256"
    spec = cfg.resident_projection if cfg.command == GRID else None
    projections = {}
    device = torch.device(cfg.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("use cpu or cuda[:index] for CUDA or ROCm")
    read = _weight_reader(cfg.checkpoint)
    names = [name for _, group in cfg.experts for _, name in group]
    subset, full = _diagonals(vars(cfg), names, cfg.check_exactness)
    capture = cfg.canonical_capture or producer_authority.canonical_capture(cfg.producer_authority)
    settings = {k: getattr(cfg, k) for k in ("ldlq_block", "ldlq_sigma", "refit_objective")}
    rows, counts, order = [], {}, {}
    exact = True if cfg.check_exactness else None
    elapsed = oracle_ns = 0
    complete = True
    with ExitStack() as stack:
        if device.type == "cuda":
            stack.enter_context(torch.cuda.device(device))
        producer = _producer(device)
        base = export.ActivationSource.from_capture(cfg.hessian, canonical_capture=capture, hout_diags=subset, **settings)
        if isinstance(base.hessians, REFERENCE_OWNER_TYPES):
            stack.callback(base.hessians.close)
        for i, (expert, group) in enumerate(cfg.experts):
            units = []
            for projection, name in group:
                w, planes = read(name + ".weight")
                units.append(Unit(expert, projection, name, w.to(device), planes, tensor_digest.tensor_identity(w)))
            if spec:
                if cfg.resident_projection["projections"] is None:
                    spec = dict(spec, projections=_shapes(units, spec["projections"]))
                if not i:
                    projections = _projection_points(cfg, spec)
            arms = list(_arms(cfg, i))
            order[expert] = [s["scale_refit"] if cfg.command == REFIT else arm for arm, s in arms]
            controls, oracle = {}, {}
            for j, (arm, scales) in enumerate(arms):
                if not j and cfg.check_exactness:
                    then = perf_counter_ns()
                    torch.manual_seed(cfg.seed)
                    for r, decoded in _run_arm(cfg, units, base, grid, scales, counts.setdefault("uncached", Counter()),
                                               fresh=True, full=full):
                        oracle[r["unit"], r["q256"]] = r, decoded
                    oracle_ns += perf_counter_ns() - then
                then = perf_counter_ns()
                torch.manual_seed(cfg.seed)
                deadline = then + PILOT_NS - elapsed if cfg.command == REFIT else None
                for r, decoded in _run_arm(cfg, units, base, grid, scales, counts.setdefault(arm, Counter()),
                                           deadline=deadline):
                    key = r["unit"], r[point_key]
                    if not j:
                        controls[key] = r
                        if cfg.check_exactness:
                            r["exactness"] = _proof(r, decoded, oracle.pop(key))
                            exact &= r["exactness"]["passed"]
                    r.update(arm=arm, paired=paired(r, controls[key]))
                    rows.append(r)
                elapsed += perf_counter_ns() - then
                if cfg.command == REFIT and elapsed >= PILOT_NS:
                    complete = False
                    break
            if not complete:
                break
    if not complete and exact:
        exact = None
    settings.update(grid=cfg.grid, seed=cfg.seed, rotation=cfg.rotation, verify=cfg.verify, rates=cfg.rates)
    if cfg.command == GRID:
        settings.update(target_bpps=cfg.target_bpps, resident_projection=spec,
                        scale_group_ks=cfg.scale_group_ks, scale_grids=cfg.scale_grids)
    return dict(schema=SCHEMA, command=cfg.command, settings=settings, order=order, producer=producer,
                complete=complete, exactness_passed=exact, counters=counts, rows=rows,
                screen_ms=elapsed / 1e6, uncached_ms=oracle_ns / 1e6,
                preparation_ms=(perf_counter_ns() - start - elapsed - oracle_ns) / 1e6,
                summary=_summary(cfg, rows, complete, exact, projections))


def _experts(data):
    if ("experts" in data) == ("units" in data):
        raise ValueError("supply exactly one of experts or units")
    if "units" in data:
        units = data.pop("units")
        if (not isinstance(units, list) or not all(isinstance(u, str) for u in units)
                or len(set(units)) != len(units)):
            raise ValueError("units must be a list of unique names")
        data["experts"] = [dict(expert="units", projections={u: u for u in units})]
    groups, seen = {}, set()
    if not isinstance(data["experts"], list) or not data["experts"]:
        raise ValueError("experts must be a nonempty list")
    for item in data["experts"]:
        if not isinstance(item, dict):
            raise ValueError("each expert must be a JSON object")
        expert, projections = item["expert"], item["projections"]
        if not isinstance(expert, str) or not expert.strip() or expert in groups:
            raise ValueError("invalid or duplicate expert")
        if not isinstance(projections, dict) or not projections:
            raise ValueError("projections must map labels to weights")
        group = groups[expert] = []
        for label, tensor in projections.items():
            if not isinstance(label, str) or not label.strip() or not isinstance(tensor, str):
                raise ValueError("invalid projection name")
            name = tensor.removesuffix(".weight")
            if not name.strip() or name in seen:
                raise ValueError(f"invalid or duplicate unit {name}")
            seen.add(name)
            group.append((label, name))
    return list(groups.items())


def _target(value):
    if type(value) not in (int, float) or not 0 < value * 256 < math.inf:
        raise ValueError(f"invalid target_bpps value {value!r}")
    scaled = value * 256
    q = round(scaled)
    if q < 1 or abs(scaled - q) > 1e-9:
        raise ValueError("target_bpps must use positive multiples of 1/256")
    return q


def _config(command, cli):
    from tessera import export, manifest
    path = cli.pop("config", None)
    data = files.read_serving_manifest(path) if path else {}
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    if "experts_json" in cli:
        spec = cli.pop("experts_json")
        cli["experts"] = (json.loads(spec, object_pairs_hook=files.unique_json_pairs)
                          if spec.lstrip().startswith("[") else files.read_serving_manifest(spec))
    data.update(cli)
    data["experts"] = _experts(data)
    defaults = dict(grid="E2M1x2", batch_size=1, seed=0, verify=True, device="cpu", rotation="none",
                    ldlq_block=export.DEFAULT_LDLQ_BLOCK, ldlq_sigma=export.DEFAULT_LDLQ_SIGMA,
                    refit_objective=dict(export.DEFAULT_REFIT_OBJECTIVE), canonical_capture=None,
                    producer_authority=None, hout_diags=None, hout_diags_sha256=None, hout_diags_index=None,
                    out_md=None, max_loss_regression=None)
    required = {"checkpoint", "hessian", "out_json", "experts"}
    fp8 = command == GRID and data.get("grid") == "E4M3"
    if command == REFIT:
        required.add("rates")
        defaults.update(refits=[4, 3, 2], scale_group_k=None, scale_grid=None,
                        check_exactness=data.get("verify", True), require_exact=False)
    else:
        if ("rates" in data) == ("target_bpps" in data):
            raise ValueError("supply exactly one of rates or target_bpps")
        if data.get("scale_refit") == 0:
            defaults["refit_objective"] = "plain"
        if fp8 and "scale_grids" in data:
            raise ValueError("E4M3 does not accept scale_grids")
        widths = manifest.MX_SCALE_GROUP_KS if fp8 else manifest.SCALE_GROUP_KS
        defaults.update(scale_refit=4, scale_group_ks=list(widths), scale_grids=[] if fp8 else ["ue4m3", "po2"],
                        rates=None, target_bpps=None, resident_projection=None)
    if missing := required - data.keys():
        raise ValueError(f"missing inputs {sorted(missing)}")
    if extra := data.keys() - defaults.keys() - required:
        raise ValueError(f"unknown settings {sorted(extra)}")
    cfg = SimpleNamespace(command=command, **(defaults | data))
    if command == GRID:
        cfg.check_exactness = cfg.require_exact = False
        if "target_bpps" in data:
            if not isinstance(cfg.target_bpps, list):
                raise ValueError("target_bpps must be a list")
            cfg.target_q256 = [_target(v) for v in cfg.target_bpps]
            cfg.target_bpps = [q / 256 for q in cfg.target_q256]
        if cfg.resident_projection is not None:
            cfg.resident_projection = _projection(cfg.resident_projection)
    for key in ("verify", "check_exactness", "require_exact"):
        if type(getattr(cfg, key)) is not bool:
            raise ValueError(f"{key} must be boolean")
    if cfg.require_exact and not cfg.check_exactness:
        raise ValueError("require_exact needs check_exactness")
    if cfg.check_exactness and not cfg.verify:
        raise ValueError("check_exactness needs verified framing")
    if cfg.rotation not in ("none", "NONE"):
        raise ValueError("cached unit verification requires rotation=none")
    cfg.rotation = "none"
    if cfg.canonical_capture is not None and cfg.producer_authority is not None:
        raise ValueError("choose canonical_capture or producer_authority")
    if isinstance(cfg.canonical_capture, str):
        cfg.canonical_capture = cfg.canonical_capture.split(",")
    for key in ("checkpoint", "hessian", "out_json", "device"):
        if not isinstance(getattr(cfg, key), str) or not getattr(cfg, key):
            raise ValueError(f"invalid {key}")
    for key in ("batch_size", "ldlq_block", "seed"):
        v = getattr(cfg, key)
        if type(v) is not int or v < (0 if key == "seed" else 1):
            raise ValueError(f"invalid {key}")
    for key in ("ldlq_sigma", "max_loss_regression"):
        v = getattr(cfg, key)
        if v is None and key == "max_loss_regression":
            continue
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (not v and key == "ldlq_sigma"):
            raise ValueError(f"invalid {key}")
    rate_key = "target_q256" if "target_bpps" in data else "rates"
    keys = ("rates", "refits") if command == REFIT else (rate_key, "scale_group_ks")
    if command == GRID and not fp8:
        keys += ("scale_grids",)
    for key in keys:
        values = getattr(cfg, key)
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError(f"expected unique {key}")
        if key != "scale_grids" and any(type(n) is not int or n < 1 for n in values):
            raise ValueError(f"invalid {key}")
    if command == REFIT:
        if cfg.refits[0] != 4 or set(cfg.refits) - {2, 3, 4}:
            raise ValueError("refits must start with 4 and may include 3 and 2")
    elif not fp8 and (16 not in cfg.scale_group_ks or "ue4m3" not in cfg.scale_grids):
        raise ValueError("scale sweep requires the (16, ue4m3) baseline")
    elif type(cfg.scale_refit) is not int or cfg.scale_refit < 0:
        raise ValueError("scale_refit must be a nonnegative integer")
    elif set(cfg.scale_group_ks) - set(widths):
        raise ValueError(f"scale_group_ks must be in {widths}")
    grid = export.grid_for_name(cfg.grid)
    for k in cfg.scale_group_ks if command == GRID else (cfg.scale_group_k,):
        if command == GRID:
            for spelling in cfg.scale_grids:
                manifest.resolve_scale_grid(grid, spelling, k, export.DEFAULT_GROUP, export.DEFAULT_HALF)
        for q in _rates(cfg, k):
            recipe = export.served_recipe(grid, q, scale_group_k=k)
            plane = manifest.ScalePlaneKind.MX if fp8 else manifest.ScalePlaneKind.LUT
            if recipe.body != manifest.BodyKind.WINDOW or recipe.scale_plane != plane:
                raise ValueError(f"Gate C requires a served WINDOW recipe with {plane.name} scales")
    return cfg


def _report(receipt, out_json, out_md):
    raw = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if out_json:
        Path(out_json).write_text(raw)
    else:
        sys.stdout.write(raw)
    if out_md:
        summary = receipt["summary"]
        columns = ["expert", "projection", "unit", "q256", "arm"]
        if "target_q256" in receipt["rows"][0]:
            columns.insert(3, "target_q256")
        if receipt["command"] == "compare":
            decision = f"Silent reassignment allowed = {summary['silent_reassignment_allowed']}"
            columns += [k + "_match" for k in HASHES] + ["byte_delta", "h_error_delta", "output_loss_delta", "wall_ratio"]
        else:
            decision = summary["decision"]
            if receipt["command"] == GRID:
                columns += ["target_bpp", "body_bpp", "scale_bpp", "resident_bytes"]
            columns += ["exact_bytes", "stripped_bytes", "bpp", "scale_grid", "half_weights", "max_span",
                        *LOSSES, "h_error_delta", "h_error_ratio", "output_loss_delta", "output_loss_ratio", "wall_ms"]
        lines = [f"# {receipt['command']}", "", decision, ""]
        if receipt["command"] == GRID:
            lines += ["The screen reports normalized H-weighted MSE (`h_error`) and output-weighted MSE "
                      "(`output_loss`).", ""]
            if receipt["settings"]["resident_projection"]:
                pricing = ("lut_stack_resident_bytes" if receipt["settings"]["resident_projection"]["backend"] == "cuda"
                           else "rdna_routed_stack_resident_bytes")
                lines += ["## Projected resident memory", "", f"Stack price from `{pricing}`.", ""]
                points = [dict(arm=arm, **p) for arm, cell in summary["arms"].items() for p in cell["points"]]
                lines += [" | ".join(points[0]), " | ".join(["---"] * len(points[0]))]
                lines += [" | ".join(map(str, point.values())) for point in points]
                lines += ["", "## Unit screens", ""]
        lines += [" | ".join(columns), " | ".join(["---"] * len(columns))]
        for row in receipt["rows"]:
            values = row | row.get("profile", {})
            if "paired" in row:
                values.update({f"{k}_{stat}": row["paired"][k][stat] for k in LOSSES for stat in ("delta", "ratio")})
            lines.append(" | ".join(str(values[k]) if values[k] is not None else "—" for k in columns))
        Path(out_md).write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (REFIT, GRID, "compare"):
        p = commands.add_parser(command, argument_default=argparse.SUPPRESS)
        p.add_argument("--out-json")
        p.add_argument("--out-md")
        if command == "compare":
            p.add_argument("a")
            p.add_argument("b")
            p.add_argument("--require-bit-exact", action="store_true")
            continue
        for key in ("config", "checkpoint", "hessian", "canonical-capture", "hout-diags", "hout-diags-sha256",
                    "hout-diags-index", "experts-json", "grid", "device", "refit-objective", "rotation"):
            p.add_argument("--" + key)
        p.add_argument(producer_authority.OPTION, help=producer_authority.HELP)
        p.add_argument("--units", nargs="+")
        p.add_argument("--rates", type=int, nargs="+")
        for key in ("batch-size", "ldlq-block", "seed"):
            p.add_argument("--" + key, type=int)
        p.add_argument("--ldlq-sigma", type=float)
        p.add_argument("--verify", action=argparse.BooleanOptionalAction)
        if command == REFIT:
            p.add_argument("--refits", nargs="+", type=int)
            p.add_argument("--scale-grid")
            p.add_argument("--scale-group-k", type=int)
            p.add_argument("--check-exactness", action=argparse.BooleanOptionalAction)
            p.add_argument("--require-exact", action=argparse.BooleanOptionalAction)
            p.add_argument("--max-loss-regression", type=float, help="Maximum relative increase in either loss")
        else:
            p.add_argument("--target-bpps", nargs="+", type=float, help="Match body plus scale bits per weight")
            p.add_argument("--resident-projection", help="Resident stack settings as JSON or a JSON file path")
            p.add_argument("--scale-refit", type=int)
            p.add_argument("--scale-grids", nargs="+")
            p.add_argument("--scale-group-ks", nargs="+", type=int)
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    try:
        if command == "compare":
            result = compare(files.read_serving_manifest(options["a"]), files.read_serving_manifest(options["b"]))
            _report(result, options.get("out_json"), options.get("out_md"))
            return int(bool(options.get("require_bit_exact") and result["summary"]["mismatch_count"]))
        cfg = _config(command, options)
        result = screen(cfg)
        _report(result, cfg.out_json, cfg.out_md)
        return int(not result["complete"] or (cfg.require_exact and not result["exactness_passed"]))
    except (KeyError, TypeError, ValueError, OSError, TesseraError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
