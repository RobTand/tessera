"""Replace a monolithic serving checkpoint's vocabulary and verify every body tensor."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoint_identity import SourceSnapshot, read_serving_manifest, sha256_file, source_inventory, write_serving_manifest
from .source_digest_cache import SourceDigestCache
from .checkpoint_files import auxiliary_files
from .embedding_export import EMBEDDING_WEIGHT, OWNER, encode_embedding, plan_embedding
from .metadata import SUPPORTED_QUANT_METHODS, requires_input_global_scale
from .serving_parts import (_module_wire_tables, checkpoint_quant_method, checkpoint_shared_tables, git_hash,
                            summarize_modules)
from .serving_plan import validate_serving_plan
from .container import SHARED_ALPHABET_SCHEMA_MINOR
from .shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
from .stock import vllm_fp4_predicate
from .vocab_geometry import require_vocab_keys

WEIGHTS = "model.safetensors"
INDEX = WEIGHTS + ".index.json"
MANIFEST = "tessera_serving_manifest.json"


def _tensor_fact(tensor):
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    return dict(dtype=str(tensor.dtype), shape=list(tensor.shape), sha256=hashlib.sha256(raw).hexdigest())


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def swap_vocab(src, bf16, out, spec, *, device, input_global_scale=None):
    src, bf16, out = map(Path, (src, bf16, out))
    if out.exists():
        raise ValueError(f"destination already exists: {out}")
    validate_serving_plan({EMBEDDING_WEIGHT: spec})
    snapshot = SourceSnapshot(src, SourceDigestCache.fingerprint)
    for path in (src / "config.json", src / MANIFEST, bf16):
        snapshot.watch(path)
    cfg = json.loads((src / "config.json").read_text())
    manifest = read_serving_manifest(src / MANIFEST)
    modules = manifest["modules"]
    inventory = source_inventory(src, snapshot=snapshot)
    if set(inventory.values()) != {WEIGHTS}:
        raise ValueError("vocabulary swap requires one monolithic model.safetensors")
    quant = cfg.get("quantization_config")
    if quant is None and not modules:
        from .export_serving import ignored_modules, serving_quantization_config

        with safe_open(str(src / WEIGHTS), framework="pt") as body:
            ignore = {name for key in inventory for name in ignored_modules(
                key, body.get_slice(key).get_shape(), cfg["architectures"][0], config=cfg, tensor_names=inventory)}
        quant = cfg["quantization_config"] = serving_quantization_config({}, sorted(ignore))
    if not isinstance(quant, dict) or quant.get("quant_method") not in SUPPORTED_QUANT_METHODS:
        raise ValueError("vocabulary swap requires a Tessera or source-precision body")
    groups = quant["config_groups"]
    previous = modules.pop(OWNER, None)
    retained = _module_wire_tables("source", src, inventory, modules)
    referenced = (retained if previous is None else
                  _module_wire_tables("source", src, inventory, {OWNER: previous}, retained))
    _, tables = checkpoint_shared_tables("source", src, manifest, referenced)
    quant["schema_minor"] = SHARED_ALPHABET_SCHEMA_MINOR
    shared = {key: tables[key] for key in retained}
    if "lm_head" in modules or any("lm_head" in group["targets"] for group in groups.values()):
        raise ValueError("independent lm_head declaration in fixed body")
    previous_keys = [EMBEDDING_WEIGHT]
    if previous is not None:
        if previous["structure"] != "tied_vocab":
            raise ValueError("expected tied_vocab source module")
        previous_keys = [OWNER + ".wire_bytes"]
        if requires_input_global_scale(previous["activation_contract"]):
            previous_keys.append(OWNER + ".trellis_input_global_scale")
    tp = manifest["totals"]["per_rank"]["tp_size"]
    with safe_open(str(bf16), framework="pt") as handle:
        plan = plan_embedding(bf16.parent, {bf16.name: handle.keys()}, cfg, spec, tp,
                              platform=manifest.get("target_platform"))
        if plan.structure != "tied_vocab":
            raise ValueError("vocabulary swap requires a tied vocabulary")
        scale = None
        if requires_input_global_scale(plan.operator):
            from .fused import shared_input_global_scale
            if input_global_scale is None:
                raise ValueError("missing calibrated input_global_scale")
            scale = torch.tensor(shared_input_global_scale([input_global_scale]), dtype=torch.float32)
            if not (scale.isfinite() & (scale > 0)).item():
                raise ValueError("input_global_scale is outside the positive finite FP32 range")
        elif input_global_scale is not None:
            raise ValueError("this activation contract does not use input_global_scale")
        weight = handle.get_tensor(EMBEDDING_WEIGHT)
        source_fact = _tensor_fact(weight)
        if spec["grid"] == "E4M3" and "scale_group_k" in spec:
            from .export_serving import _encode_mx_vocab

            blob, scheme, record, _ = _encode_mx_vocab(weight.to(device), plan, spec["scale_group_k"], fit_tp=tp,
                                                       verify=True, shared_tables=shared)
        else:
            blob, scheme, record, _ = encode_embedding(
                weight.to(device), plan, verify=True, fit_tp=tp, stock_twin=False,
                input_global_scale=None if scale is None else scale.item(), shared_tables=shared)

    additions = {OWNER + ".wire_bytes": blob}
    if scale is not None:
        additions[OWNER + ".trellis_input_global_scale"] = scale
        record["input_global_scale"] = scale.item()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".tied-vocab-") as scratch:
        dest = Path(scratch) / "checkpoint"
        dest.mkdir()
        with safe_open(str(src / WEIGHTS), framework="pt") as body:
            require_vocab_keys(body.keys(), previous_keys)
            index = json.loads((src / INDEX).read_text()) if (src / INDEX).exists() else {}
            payload = {key: body.get_tensor(key) for key in body.keys() if key not in previous_keys}
            before = {key: _tensor_fact(t) for key, t in payload.items()}
            passthrough = manifest["totals"]["passthrough_bytes"]
            if previous is None:
                old = body.get_tensor(EMBEDDING_WEIGHT)
                if old.dtype != torch.bfloat16 or old.shape != weight.shape:
                    raise ValueError("source vocabulary must match configured BF16 geometry")
                passthrough -= old.nbytes
            save_file(dict(payload, **additions), dest / WEIGHTS, metadata=body.metadata())
        file_size = (dest / WEIGHTS).stat().st_size
        sidecar, shared_record = checkpoint_sidecar(shared)
        if sidecar:
            (dest / SIDECAR_NAME).write_bytes(sidecar)
            manifest["shared_alphabets"] = shared_record
        with safe_open(str(dest / WEIGHTS), framework="pt") as saved:
            if set(saved.keys()) != set(before) | set(additions):
                raise ValueError("vocabulary swap changed checkpoint keys")
            for key in saved.keys():
                fact = before[key] if key in before else _tensor_fact(additions[key])
                if _tensor_fact(saved.get_tensor(key)) != fact:
                    raise ValueError(f"vocabulary swap verification failed for {key}")
            if index or sidecar:
                index["weight_map"] = dict.fromkeys(saved.keys(), WEIGHTS)
                index.setdefault("metadata", {})["total_size"] = file_size
                _write_json(dest / INDEX, index)

        for name in list(groups):
            if OWNER in groups[name]["targets"]:
                if previous is None or groups[name]["targets"] != [OWNER]:
                    raise ValueError("source vocabulary has conflicting declarations")
                del groups[name]
        if "tessera_model_embed_tokens" in groups:
            raise ValueError("tessera_model_embed_tokens group name belongs to another target")
        groups["tessera_model_embed_tokens"] = dict(format="TESSERA", targets=[OWNER], scheme=scheme)
        quant["ignore"] = [name for name in quant["ignore"] if name not in (OWNER, "lm_head")]
        quant["quant_method"] = checkpoint_quant_method(groups)
        modules[OWNER] = record
        fit = manifest["totals"]["per_rank"]
        for rank in fit["ranks"]:
            items = rank["items"]
            items.pop("embedding_gather_bytes", None)
            items["tied_vocab_bytes"] = record["resident_bytes_by_rank"][rank["rank"]]
            rank["total_bytes"] = sum(items.values())
        manifest["totals"] = dict(summarize_modules(modules, passthrough, file_size + len(sidecar), len(sidecar)),
                                  per_rank=fit)
        plan_json = dict(manifest.get("plan") or {}, **{EMBEDDING_WEIGHT: spec})
        _write_json(dest / "tessera_plan.json", plan_json)
        body_git = manifest.get("git")
        manifest.update(git=git_hash(), plan=plan_json, plan_json="tessera_plan.json",
                        plan_sha256=sha256_file(dest / "tessera_plan.json"),
                        arm=f"fixed body {src.name}, tied vocabulary {plan.grid.name} q256={plan.q256}",
                        vllm_fp4_predicate=vllm_fp4_predicate(quant["quant_method"], quant["format"]))
        _write_json(dest / "config.json", cfg)
        manifest["vocab_swap"] = dict(body_export_git=body_git, source=str(src.resolve()), source_manifest_sha256=sha256_file(src / MANIFEST),
            bf16_source=str(bf16.resolve()), bf16_tensor=source_fact, body_tensors=before,
            checkpoint_sha256=sha256_file(dest / WEIGHTS), config_sha256=sha256_file(dest / "config.json"))
        write_serving_manifest(dest / MANIFEST, manifest)
        if (src / "tessera_manifest.json").is_file():
            write_serving_manifest(dest / "tessera_manifest.json", manifest)
        for aux in auxiliary_files(src):
            if aux.name not in ("config.json", INDEX, MANIFEST, "tessera_manifest.json", "tessera_plan.json"):
                snapshot.watch(aux)
                shutil.copy2(aux, dest / aux.name)
        snapshot.require_unchanged()
        dest.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("bf16", type=Path, help="safetensors file containing model.embed_tokens.weight")
    parser.add_argument("out", type=Path)
    parser.add_argument("--entry", required=True, type=json.loads)
    parser.add_argument("--input-global-scale", type=float)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    swap_vocab(args.source, args.bf16, args.out, args.entry, device=args.device, input_global_scale=args.input_global_scale)


if __name__ == "__main__":
    main()
