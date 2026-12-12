#!/usr/bin/env python3
"""Score eager RDNA or CUDA batch logits against a BF16 teacher. Run inside the serving image."""
from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import served_kl as kl
from tessera.arithmetic_models import validate_platform_token
from tessera.image_metadata import CENSUS_IMAGE_ENV, declared_reference
from tessera.metadata import module_activation_contract, route_family_for_grid
from tessera.rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS, is_rdna_regdirect_decoder
from tessera.serving.backend import probed_platform_token
from tessera.serving.census import STRUCTURE_BY_RECORD_KIND
from tessera.serving.dispatch_spec import launch_pairs, moe_census_symbol_base
from tessera.serving.storage import resident_storage_bytes, storage_allocations, storage_identity
from tessera.serving.telemetry import observe_routes
from tessera.serving.tied_vocab import tied_launch_pairs

CHUNK_ROWS = 16


def served_platform(token):
    """Refuse a platform token that no served route runs on."""
    validate_platform_token(token, "--platform")
    kl.require(not token.startswith("gfx") or token in RDNA_REGDIRECT_PLATFORMS,
               f"--platform {token}: RDNA serving needs one of {sorted(RDNA_REGDIRECT_PLATFORMS)}")
    return token


@functools.cache
def route_pairs(family, operator, structure, platform):
    pairs = launch_pairs(family, structure=structure, platform=platform, regime="batch", mode="resident",
                         activation_contract=operator, include_experimental=True)
    return frozenset(pair for pair in pairs if is_rdna_regdirect_decoder(pair[1]) == platform.startswith("gfx"))


def live_modules(model, manifest):
    live = {name: layer for name, layer in model.named_modules()
            if callable(getattr(getattr(layer, "quant_method", None), "resident_tensors", None))}
    modules = {}
    for name, spec in manifest["modules"].items():
        # vLLM can keep the quant method on the RoutedExperts child of a fused stack.
        live_name = name if name in live else f"{name}.routed_experts"
        kl.require(live_name in live, f"pricing: missing live module {name}")
        modules[live.pop(live_name)] = (name, spec)
    kl.require(not live, f"pricing: undeclared live modules {list(live)}")
    return modules


def audit_pricing(modules, manifest_total):
    total = 0
    for layer, (name, spec) in modules.items():
        prepared = list(layer.quant_method.resident_tensors(layer))
        if spec.get("structure") == "tied_vocab":
            params_and_buffers = [*layer.named_parameters(recurse=False), *layer.named_buffers(recurse=False)]
            prepared_allocs = set(storage_allocations(prepared))
            extra = {alloc for alloc in storage_allocations(params_and_buffers) if alloc not in prepared_allocs}
            kl.require(not extra, f"pricing {name}: tied_vocab retained non-prepared parameter or buffer storage")
            owned = [*prepared, *params_and_buffers]
        else:
            owned = [*prepared, *((key, buf) for key, buf in layer.named_buffers(recurse=False)
                                  if key in ("row_scale", "scale_b"))]
        served = resident_storage_bytes(owned)
        priced = spec["resident_bytes_resident_mode"]
        kl.require(type(priced) is int and priced == served, f"pricing {name}: served {served}, priced {priced}")
        total += served

    kl.require(total == manifest_total, f"pricing manifest total {manifest_total}, served {total}")
    return {"exact_match_all_modules": True, "modules": len(modules), "total_priced_bytes": manifest_total,
            "total_served_bytes": total, "total_delta_bytes": total - manifest_total}


def module_family(spec, name):
    if spec.get("structure") != "tied_vocab":
        return spec.get("family")
    family = route_family_for_grid(spec.get("grid"))
    kl.require(spec.get("family", family) == family, f"tied_vocab family differs from grid for {name}")
    return family


def audit_routes(events, modules, platform_name, routes):
    served_platform(platform_name)
    seen = set()
    tied_ops = {}
    for layer, route in events:
        kl.require(layer in modules, "observed route outside priced modules")
        name, spec = modules[layer]
        kl.require(route is not None, f"incomplete route for {name}")
        structure = spec.get("structure", "dense")
        kl.require(route["platform"] == platform_name, f"route platform for {name}: {route['platform']}, expected {platform_name}")
        kl.require(route["state"] == "served", f"route state for {name}: {route['state']}")
        pair = route["symbol"], route["decoder"]
        family = module_family(spec, name)
        operator = module_activation_contract(family, spec, name)
        matches = route.get("contract") == operator and route.get("policy") == f"{family}:resident"
        if structure == "tied_vocab":
            kind = route["kind"]
            expected = tied_launch_pairs(spec, platform_name)
            kl.require(kind in expected and pair == expected[kind] and matches,
                       f"unexpected tied_vocab route for {name}: {route}")
            kl.require(route.get("owner_id") == id(layer)
                       and route.get("storage_id") == storage_identity(layer.quant_method.resident_tensors(layer)),
                       f"tied_vocab owner or storage mismatch for {name}")
            tied_ops.setdefault(layer, set()).add(kind)
        else:
            kl.require(structure in routes and STRUCTURE_BY_RECORD_KIND.get(route["kind"]) == structure,
                       f"unexpected route for {name}: {route}")
            kl.require(matches, f"activation contract or policy mismatch for {name}: {route}")
            symbol = moe_census_symbol_base(pair[0]) if route["kind"] == "moe" else pair[0]
            kl.require((symbol, pair[1]) in route_pairs(family, operator, structure, platform_name),
                       f"non-{'RDNA' if platform_name.startswith('gfx') else platform_name} route for {name}: {pair}")
        group = routes[structure]
        for key in ("symbol", "decoder", "platform", "state"):
            group[key + "s"].add(route[key])
        counts = group["module_dispatches"]
        counts[name] = counts.get(name, 0) + 1
        seen.add(layer)
    for layer, (name, spec) in modules.items():
        if spec.get("structure") == "tied_vocab":
            kl.require(len(tied_ops.get(layer, ())) == 2, f"missing tied_vocab gather or projection for {name}")
        kl.require(layer in seen, f"missing route for {name} ({spec.get('structure', 'dense')})")
    kl.require(all(group["module_dispatches"] for group in routes.values()), "missing dense or routed_moe route")


@torch.inference_mode()
def capture_window(llm, model, tokens, sampling, teacher):
    captures = []

    def capture(_model, args, kwargs, hidden):
        used = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        captures.append((used.tolist(), positions.tolist(), hidden.detach().clone()))

    with model.register_forward_hook(capture, with_kwargs=True):
        generation, = llm.generate([{"prompt_token_ids": tokens}], sampling, use_tqdm=False)
    kl.require(len(captures) == 1, "expected one held-out prefill forward")
    used, positions, hidden = captures[0]
    kl.require(used == tokens and positions == list(range(len(tokens))) and hidden.shape[0] == len(tokens),
               "held-out prefill token or position mismatch")
    # V1 projects all next-token rows of an unchunked prompt in one GEMM.
    logits = model.compute_logits(hidden[:-1])
    kl.require(logits.shape == teacher.shape, "student logits shape differs from teacher")
    chunks, head_logps = [], []
    labels = torch.tensor(tokens[1:], device=logits.device)
    for start in range(0, len(labels), CHUNK_ROWS):
        rows = slice(start, start + CHUNK_ROWS)
        block, targets = logits[rows], labels[rows]
        chunks.append(kl.full_vocab_kl_rows(teacher[rows], block, targets=targets))
        head_logps.extend(block.float().log_softmax(-1).gather(1, targets[:, None]).flatten().tolist())
    sample, = generation.outputs
    token, = sample.token_ids
    anchor = kl.sampler_anchor(model.compute_logits(hidden[-1:]), token, sample.logprobs[0][token].logprob,
                               len(tokens) - 1, teacher.shape[1])
    alignment = kl.prompt_alignment(getattr(generation, "prompt_logprobs", None), tokens[1:], head_logps, teacher.shape[1])
    return chunks, anchor, alignment


def score(args, llm, model, sampling, runtime, snapshot):
    kl.require(args.mode == "eager", f"execution_mode {args.mode}, expected eager")
    kl.require(runtime["platform"] == args.platform, f"device platform {runtime['platform']}, expected {args.platform}")
    ids, gate, teacher, records = kl.load_corpus(args.teacher_manifest, args.gate_ids, args.gate_ids_sha256)
    limit = len(ids) if args.max_windows is None else args.max_windows
    kl.require(0 < limit <= len(ids), "max_windows outside gate corpus")
    files, shards, metadata, _ = snapshot
    manifest = metadata["tessera_serving_manifest.json"]
    config = metadata["config.json"]
    kl.require(config["vocab_size"] == teacher["vocab_size"], "checkpoint and teacher vocab_size differ")
    checkpoint = {"dir": str(args.checkpoint), "config_sha256": files["config.json"],
                  "manifest_sha256": files["tessera_serving_manifest.json"], "weight_shards": shards}
    if "model.safetensors.index.json" in files:
        checkpoint["weight_index_sha256"] = files["model.safetensors.index.json"]
    modules = live_modules(model, manifest)
    groups = config.get("quantization_config", {}).get("config_groups", {})
    schemes = {}
    for group in groups.values():
        for target in group.get("targets", ()):
            kl.require(target not in schemes, f"duplicate scheme for {target}")
            schemes[target] = group["scheme"]
    for layer, (name, spec) in modules.items():
        scheme = schemes.get(name, {})
        if spec.get("structure") == "tied_vocab":
            kl.require(getattr(model, "lm_head", None) is layer, f"pricing {name}: tied_vocab lm_head has a different owner")
            # A source-precision body can price just the RDNA vocabulary in the manifest.
            if len(modules) == 1 and args.platform.startswith("gfx") and "quantization_config" not in config:
                scheme = spec
            library = scheme.get("native_library")
            kl.require(scheme.get("grid") == spec.get("grid") and spec.get("native_library", library) == library,
                       f"scheme differs from priced module {name}")
            modules[layer] = name, dict(spec, native_library=library)
        family = module_family(scheme, name)
        kl.require(family and family == module_family(spec, name)
                   and scheme.get("structure", "dense") == spec.get("structure", "dense")
                   and module_activation_contract(family, scheme, name) == spec.get("activation_contract"),
                   f"scheme differs from priced module {name}")
    structures = {spec.get("structure", "dense") for _, spec in modules.values()}
    required = structures if structures == {"tied_vocab"} else {"dense", "routed_moe"} | structures
    routes = {structure: dict(symbols=set(), decoders=set(), platforms=set(), states=set(), module_dispatches={})
              for structure in sorted(required)}
    windows, anchors, chunks = [], [], []
    shape = (gate["rows"] - 1, teacher["vocab_size"])
    for i, record in enumerate(records):
        window, identity = kl.load_window(args.teacher_manifest.parent, record, shape)
        teacher["windows"].append(identity)
        if i < limit:
            with observe_routes() as events:
                rows, anchor, alignment = capture_window(llm, model, ids[i], sampling, window)
            audit_routes(events, modules, args.platform, routes)
            pricing = audit_pricing(modules, manifest["totals"]["resident_mode_bytes"])
            anchors.append(dict(window=i, **anchor))
            windows.append(dict(window=i, dispatch_count=len(events), prompt_logprobs=alignment, **kl.summarize(rows)))
            chunks.extend(rows)
        else:
            for block in window.split(CHUNK_ROWS):
                kl.check_teacher(block)
        del window
    for group in routes.values():
        for key in ("symbols", "decoders", "platforms", "states"):
            group[key] = sorted(group[key])
    dispatch_count = sum(w["dispatch_count"] for w in windows)
    summary = kl.summarize(chunks)
    receipt = dict(schema="tessera.served-kl/1", status="pass", regime="batch", execution_mode=args.mode,
                   scoring_dtype="float64", capture_mechanism="forward_hook_compute_logits_with_sampler_anchor",
                   scored_row_prompt_logprobs_verified=all(w["prompt_logprobs"]["verified"] for w in windows),
                   teacher=teacher, gate_ids=dict(gate, scored_windows=limit, scored_positions=summary["positions"]),
                   checkpoint=checkpoint, runtime=runtime, routes=dict(routes, dispatch_count=dispatch_count, fallback_count=0),
                   pricing_audit=pricing, anchors=anchors, per_window=windows, **summary)
    data = json.dumps(receipt, allow_nan=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, mode="w") as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "gate-ids", "teacher-manifest", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gate-ids-sha256", help="Additional required digest for the gate corpus")
    parser.add_argument("--mode", choices=["eager"], default="eager")
    parser.add_argument("--platform", default="gfx1201", help="gfx1151, gfx1201 or a CUDA token such as sm_121")
    parser.add_argument("--tessera-commit", required=True)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.70)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new receipt")
    served_platform(args.platform)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    kl.require(os.environ.setdefault("TESSERA_SERVE_MODE", "resident") == "resident", "resident serving required")
    from tessera.serving import register
    import vllm

    register()
    declaration = declared_reference(os.environ.get(CENSUS_IMAGE_ENV, ""))
    runtime = {"device": torch.cuda.get_device_properties(0).name, "platform": probed_platform_token(0, torch),
               "tessera_commit": args.tessera_commit, "image": declaration["image"],
               "image_declaration": declaration["record"],
               "versions": {"torch": torch.__version__, "vllm": vllm.__version__, "hip": torch.version.hip,
                            "cuda": torch.version.cuda, "python": platform.python_version()}}
    args.checkpoint = args.checkpoint.resolve(strict=True)
    snapshot = kl.checkpoint_snapshot(args.checkpoint)
    llm = vllm.LLM(model=str(args.checkpoint), dtype="bfloat16", enforce_eager=True, tensor_parallel_size=1,
                   max_model_len=args.max_model_len, max_num_batched_tokens=args.max_model_len, max_num_seqs=1,
                   gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=False,
                   enable_chunked_prefill=False, distributed_executor_backend="uni", async_scheduling=False)
    kl.verify_checkpoint(snapshot, kl.checkpoint_snapshot(args.checkpoint))
    sampling = vllm.SamplingParams(max_tokens=1, temperature=0, logprobs=1, prompt_logprobs=1,
                                   detokenize=False, ignore_eos=True)
    model = llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
    score(args, llm, model, sampling, runtime, snapshot)


if __name__ == "__main__":
    main()
