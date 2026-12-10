"""tessera#2909 small-model A/B: hout_diag row weight against row_weight=None.

A screen, not a serve.  Three stages:

``calibrate``  one pass over wikitext-2 train: the input Hessian of every
               decoder Linear, ``H = E[x x^T]``, and its output-channel Fisher
               diagonal ``hout = E[(d log p(y|x) / d out_r)^2]`` with ``y``
               drawn from the model's own predictive distribution (the true
               Fisher, one Monte Carlo label per token).
``encode``     every Linear through ``tessera.export.encode_linears`` (the
               exporter's recipe for the rung, LDLQ and the Hessian refit from
               ``ActivationSource``), same-shape units joined, a pool of CPU
               workers.  The two arms differ only in ``hout_diags``.  Each blob
               is decoded by the stock reader (``unit_codec.read_unit_artifact``).
``eval``       the decoded weights replace the BF16 ones and the logit KL
               against the BF16 teacher is read on held-out wikitext-2 test.

Resume is bound, not trusted.  Every encode task file carries the setup it was
encoded under (model, calibration, encoder source seal, rung), and every
report entry carries that setup and the digest of the held-out population.
``paired`` refuses, by field name, to pair two arms that differ in either: a
stale ``none`` beside a fresh ``hout`` is two experiments, not one.
"""
import argparse
import hashlib
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path

import torch
import torch.nn.functional as F


def token_chunks(model_dir, parquet, count, seq):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    step = len(ids) // count          # spread the chunks over the whole split
    chunks = torch.stack([ids[i * step: i * step + seq] for i in range(count)])
    return chunks, hashlib.sha256(text.encode()).hexdigest()


def load_model(model_dir, device):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()


def layer_linears(model):
    return {n: m for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and n.startswith("model.layers.")}


def calibrate(a):
    model = load_model(a.model, a.device)
    ids, text_sha = token_chunks(a.model, a.train, a.calib_seqs, a.seq)
    linears = layer_linears(model)
    H = {n: torch.zeros(m.in_features, m.in_features, device=a.device) for n, m in linears.items()}
    Fd = {n: torch.zeros(m.out_features, device=a.device) for n, m in linears.items()}

    def hook(name):
        def fwd(mod, inp, out):
            x = inp[0].detach().reshape(-1, mod.in_features).float()
            H[name].addmm_(x.T, x)

            def grad(g):            # accumulate only; returning a tensor would replace g
                Fd[name].add_(g.detach().reshape(-1, mod.out_features).float().pow(2).sum(0))

            out.register_hook(grad)
        return fwd

    hooks = [m.register_forward_hook(hook(n)) for n, m in linears.items()]
    gen = torch.Generator(device="cpu").manual_seed(1)
    t0 = time.time()
    for row in ids:
        model.zero_grad(set_to_none=True)
        logits = model(row[None].to(a.device)).logits[0].float()
        label = torch.multinomial(logits.detach().softmax(-1).cpu(), 1, generator=gen)[:, 0]
        F.cross_entropy(logits, label.to(a.device), reduction="sum").backward()
    for h in hooks:
        h.remove()
    n = ids.numel()
    provenance = {"text_sha256": text_sha, "fit_tokens": int(n),
                  "fit_ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                  "model": a.model, "seqlen": a.seq, "source": "wikitext-2-raw-v1/train"}
    torch.save({"H": {k: (v / n).cpu() for k, v in H.items()},
                "hout": {k: (v / n).cpu() for k, v in Fd.items()},
                "provenance": provenance}, Path(a.out) / "calibration.pt")
    print(f"calibration {time.time() - t0:.0f}s over {n} tokens", flush=True)


_W = {}


def _worker_init(model_dir, out, threads):
    from safetensors import safe_open

    torch.set_num_threads(threads)
    _W["weights"] = safe_open(str(Path(model_dir) / "model.safetensors"), "pt")
    _W["cal"] = Path(out) / "cal"


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def task_setup(a, spec) -> dict:
    """What one rung's encodes depend on, besides the arm."""
    from tessera.cached_unit import encoder_source_sha256

    out = Path(a.out)
    return {"model_sha256": file_sha256(Path(a.model) / "model.safetensors"),
            "calibration_sha256": file_sha256(out / "calibration.pt"),
            "encoder_source_sha256": encoder_source_sha256(), "rung": spec}


def agree(records: list, what: str) -> dict:
    """The one record ``records`` all are, or a refusal naming the first field that differs."""
    first = records[0]
    for other in records[1:]:
        for key in sorted(set(first) | set(other)):
            if first.get(key) != other.get(key):
                raise ValueError(f"{what} disagree on {key!r}: {first.get(key)!r} vs {other.get(key)!r}")
    return first


def population_digest(model_sha256: str, test_sha256: str, ids: torch.Tensor) -> str:
    """Canonical digest binding model weights, test source, sequence shape, and exact token IDs."""
    return hashlib.sha256(json.dumps({
        "model_sha256": model_sha256,
        "test_sha256": test_sha256,
        "shape": list(ids.shape),
        "ids_sha256": hashlib.sha256(ids.contiguous().cpu().numpy().tobytes()).hexdigest(),
    }).encode()).hexdigest()


def _load_split_stamp(split: Path) -> dict:
    stamp = split / "calibration.sha256"
    if not stamp.is_file():
        raise ValueError(f"{split}: calibration_sha256 stamp is missing")
    try:
        manifest = json.loads(stamp.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{split}: calibration_sha256 stamp is corrupt: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("units"), dict) or not manifest["units"]:
        raise ValueError(f"{split}: calibration_sha256 stamp is malformed")
    return manifest


def verify_calibration_shard(split: Path, unit: str) -> None:
    """Verify ``split / f'{unit}.pt'`` and ``provenance.json`` against ``calibration.sha256``."""
    manifest = _load_split_stamp(split)
    prov = split / "provenance.json"
    if not prov.is_file() or file_sha256(prov) != manifest.get("provenance_sha256"):
        raise ValueError(f"{split}: provenance.json digest disagrees with calibration_sha256 stamp")
    want = manifest["units"].get(unit)
    shard = split / f"{unit}.pt"
    if want is None or not shard.is_file() or file_sha256(shard) != want:
        raise ValueError(f"{split}: shard {unit}.pt digest disagrees with calibration_sha256 stamp")


def prepare_calibration_split(out: Path) -> str:
    """Split ``calibration.pt`` into per-unit files bound by SHA-256, refusing stale or tampered splits."""
    cal_path = out / "calibration.pt"
    cal_sha = file_sha256(cal_path)
    split = out / "cal"
    stamp = split / "calibration.sha256"
    if (split / "provenance.json").exists() or stamp.exists():
        manifest = _load_split_stamp(split)
        if manifest.get("calibration_sha256") != cal_sha:
            raise ValueError(
                f"{split}: calibration_sha256 disagrees with {cal_path}: "
                f"{manifest.get('calibration_sha256')!r} vs {cal_sha!r}"
            )
        prov = split / "provenance.json"
        if not prov.is_file() or file_sha256(prov) != manifest.get("provenance_sha256"):
            raise ValueError(f"{split}: provenance.json digest disagrees with calibration_sha256 stamp")
        for unit, want in sorted(manifest["units"].items()):
            shard = split / f"{unit}.pt"
            if not shard.is_file() or file_sha256(shard) != want:
                raise ValueError(f"{split}: shard {unit}.pt digest disagrees with calibration_sha256 stamp")
        return cal_sha
    split.mkdir(exist_ok=True)
    cal = torch.load(cal_path)
    units_sha = {}
    for n in sorted(cal["H"]):
        shard = split / f"{n}.pt"
        torch.save({"H": cal["H"][n], "hout": cal["hout"][n]}, shard)
        units_sha[n] = file_sha256(shard)
    prov = split / "provenance.json"
    prov.write_text(json.dumps(cal["provenance"]))
    manifest = {
        "calibration_sha256": cal_sha,
        "provenance_sha256": file_sha256(prov),
        "units": units_sha,
    }
    stamp.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    del cal
    return cal_sha


def paired(x: dict, y: dict) -> dict:
    """The paired statistics of arm ``x`` (``none``) and arm ``y`` (``hout``).

    Refuses unless both were encoded under one setup and evaluated on one
    population with equal sequence counts.  ``matched_bytes`` certifies both
    the priced plane bytes and the serialised blob length, unit by unit.
    """
    agree([x["setup"], y["setup"]], "the two arms' encode setups")
    agree([{"population": x["population"]}, {"population": y["population"]}],
          "the two arms' evaluation populations")
    kx, ky = x["kl_per_seq"], y["kl_per_seq"]
    if len(kx) != len(ky) or len(kx) < 2:
        raise ValueError(f"the two arms' kl_per_seq counts disagree or are <2: {len(kx)} vs {len(ky)}")
    diff = [b - c for c, b in zip(kx, ky)]
    mean = sum(diff) / len(diff)
    sd = math.sqrt(sum((v - mean) ** 2 for v in diff) / (len(diff) - 1))
    plane = x["unit_plane_bytes_sha256"] == y["unit_plane_bytes_sha256"]
    blob = x["unit_blob_bytes_sha256"] == y["unit_blob_bytes_sha256"]
    return {"matched_plane_bytes": plane, "matched_blob_bytes": blob, "matched_bytes": plane and blob,
            "blobs_differ": x["blobs_sha256"] != y["blobs_sha256"],
            "delta_kl_mean": mean, "delta_kl_stderr": sd / math.sqrt(len(diff)),
            "kl_ratio": y["kl_mean"] / x["kl_mean"],
            "hout_better_seqs": sum(v < 0 for v in diff), "seqs": len(diff)}


def _encode_task(task):
    from tessera.activation_source import ActivationSource
    from tessera.alphabet import grid_for_name
    from tessera.export import encode_linears, wire_recipe
    from tessera.unit_codec import read_unit_artifact

    spec, arm, names, path, setup = task
    grid_name, q256 = spec.split(":")
    grid, q256 = grid_for_name(grid_name), int(q256)
    for n in names:
        verify_calibration_shard(_W["cal"], n)
    cal = {n: torch.load(_W["cal"] / f"{n}.pt") for n in names}
    provenance = json.loads((_W["cal"] / "provenance.json").read_text())
    source = ActivationSource({n: cal[n]["H"] for n in names}, provenance,
                              hout_diags={n: cal[n]["hout"] for n in names} if arm == "hout" else None)
    plane = wire_recipe(grid, q256).scale_plane
    ws = [_W["weights"].get_tensor(n + ".weight").float() for n in names]
    kws = [source.for_unit(n + ".weight", w.shape[1], scale_plane=plane) for n, w in zip(names, ws)]
    t0 = time.time()
    decoded, meta = {}, {}
    for n, w, exported in zip(names, ws, encode_linears(ws, grid=grid, q256=q256, names=names, per_unit=kws)):
        d = read_unit_artifact(exported.blob)
        assert d.shape == w.shape
        decoded[n] = d.float()
        meta[n] = {"plane_bytes": exported.exact_bytes, "blob_bytes": len(exported.blob),
                   "params": w.numel(), "sha256": hashlib.sha256(exported.blob).hexdigest()}
    torch.save(decoded, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps({"setup": setup, "units": meta}))
    return f"{spec}/{arm} {names[0]} x{len(names)} {time.time() - t0:.0f}s"


def plan(a, spec, arm):
    """The encode tasks of one rung and arm: ``(names, path)``, named, never globbed."""
    from safetensors import safe_open

    keep = {int(x) for x in a.layers.split(",") if x}
    with safe_open(str(Path(a.model) / "model.safetensors"), "pt") as f:
        shapes = {k[:-len(".weight")]: tuple(f.get_slice(k).get_shape()) for k in f.keys()
                  if k.startswith("model.layers.") and k.endswith("_proj.weight")}
    groups = {}
    for n in sorted(shapes):
        if not keep or int(n.split(".")[2]) in keep:
            groups.setdefault((n.rsplit(".", 1)[1], shapes[n]), []).append(n)
    d = Path(a.out) / "enc" / spec.replace(":", "@") / arm
    return [(members[i:i + a.batch], d / f"{kind}-{i:03d}", math.prod(shape))
            for (kind, shape), members in sorted(groups.items())
            for i in range(0, len(members), a.batch)]


def encode(a):
    out = Path(a.out)
    prepare_calibration_split(out)
    tasks = []
    for spec in a.rungs.split(","):
        setup = task_setup(a, spec)
        for arm in a.arms.split(","):
            # Rung by rung, so each rung's pair finishes early; largest work first in it.
            for names, path, size in sorted(plan(a, spec, arm), key=lambda t: -t[2] * len(t[0])):
                path.parent.mkdir(parents=True, exist_ok=True)
                done = path.with_suffix(".json")
                if done.exists():      # a resumed task must be this setup's, or the run stops
                    agree([setup, json.loads(done.read_text())["setup"]], f"{done} and this run")
                else:
                    tasks.append((spec, arm, names, path, setup))
    print(f"{len(tasks)} encode tasks on {a.workers} workers", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, _worker_init, (a.model, a.out, a.threads)) as pool:
        for i, line in enumerate(pool.imap_unordered(_encode_task, tasks)):
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:.0f}s] {line}", flush=True)


@torch.no_grad()
def evaluate(a):
    out = Path(a.out)
    device = a.device
    teacher, student = load_model(a.model, device), load_model(a.model, device)
    ids, test_sha = token_chunks(a.model, a.test, a.eval_seqs, a.seq)
    units = layer_linears(student)
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    population = population_digest(
        file_sha256(Path(a.model) / "model.safetensors"), test_sha, ids
    )
    report["setup"] = {"model": a.model, "test_sha256": test_sha, "eval_seqs": a.eval_seqs,
                       "seq": a.seq, "eval_tokens": int(ids.numel()), "population": population}
    for spec in a.rungs.split(","):
        tag = spec.replace(":", "@")
        for arm in a.arms.split(","):
            meta, done, setups = {}, set(), []
            for names, path, _ in plan(a, spec, arm):     # every planned unit, or KeyError
                record = json.loads(path.with_suffix(".json").read_text())
                setups.append(record["setup"])
                meta.update(record["units"])
                for n, w in torch.load(path.with_suffix(".pt")).items():
                    units[n].weight.copy_(w.to(device))
                    done.add(n)
                assert done >= set(names), f"{path}: units missing"
            per_seq, hits = [], 0
            for row in ids:
                t = teacher(row[None].to(device)).logits[0].float().log_softmax(-1)
                s = student(row[None].to(device)).logits[0].float().log_softmax(-1)
                per_seq.append(float((t.exp() * (t - s)).sum(-1).mean()))
                hits += int((t.argmax(-1) == s.argmax(-1)).sum())
            for n in done:                      # restore BF16 for the next arm
                units[n].weight.copy_(teacher.get_submodule(n).weight)
            total = sum(v["plane_bytes"] for v in meta.values())
            params = sum(v["params"] for v in meta.values())

            def per_unit(field):
                return hashlib.sha256(json.dumps(
                    {n: v[field] for n, v in sorted(meta.items())}).encode()).hexdigest()

            report[f"{tag}/{arm}"] = {
                "setup": agree(setups, f"{tag}/{arm} encode tasks"), "population": population,
                "units": len(done), "bytes": total, "bpp": 8 * total / params,
                "blob_bytes": sum(v["blob_bytes"] for v in meta.values()),
                "unit_plane_bytes_sha256": per_unit("plane_bytes"),
                "unit_blob_bytes_sha256": per_unit("blob_bytes"),
                "blobs_sha256": hashlib.sha256(json.dumps(
                    {n: v["sha256"] for n, v in sorted(meta.items())}).encode()).hexdigest(),
                "kl_mean": sum(per_seq) / len(per_seq), "kl_per_seq": per_seq,
                "top1": hits / ids.numel()}
            r = report[f"{tag}/{arm}"]
            print(f"{tag}/{arm}: units {r['units']} bpp {r['bpp']:.4f} KL {r['kl_mean']:.5f} "
                  f"top1 {r['top1']:.4f}", flush=True)
        x, y = report.get(f"{tag}/none"), report.get(f"{tag}/hout")
        if x and y:
            report[f"{tag}/paired"] = paired(x, y)
            print(f"{tag}/paired: {report[f'{tag}/paired']}", flush=True)
        report_path.write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calibrate", "encode", "eval"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train")
    ap.add_argument("--test")
    ap.add_argument("--rungs", default="")
    ap.add_argument("--arms", default="none,hout")
    ap.add_argument("--layers", default="", help="comma list of decoder layer indices; empty is all")
    # Both stages must agree on --layers and --batch: they name the same task files.
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--eval-seqs", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    {"calibrate": calibrate, "encode": encode, "eval": evaluate}[a.stage](a)


if __name__ == "__main__":
    main()
