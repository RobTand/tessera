"""Check Qwen4 stacked names against the installed vLLM loader."""
import argparse
import hashlib
import json
from pathlib import Path

from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel


def check(selection, index):
    mapper = Qwen4ExpModel.hf_to_vllm_mapper
    targets = {
        name.removeprefix("model.language_model.")
        for group in selection["config_groups"].values()
        for name in group["targets"]
    }
    constituents = {
        "in_proj_qkvz": (("in_proj_qkv", (0, 1, 2)), ("in_proj_z", 3)),
        "in_proj_ba": (("in_proj_b", 0), ("in_proj_a", 1)),
    }
    expected = {}
    gdn = set()
    for owner in sorted(targets):
        parent, _, component = owner.rpartition(".")
        if component not in constituents:
            continue
        gdn.add(owner)
        for role, shard in constituents[component]:
            expected[f"{parent}.{role}.weight"] = (owner, owner + ".weight", shard)
        for suffix in ("wire_bytes", "trellis_input_global_scale"):
            key = f"{owner}.{suffix}"
            expected[key] = (owner, key, None)

    differences = []
    collisions = set()
    for key, (owner, mapped, shard) in expected.items():
        actual = mapper._map_name_with_shard(key)
        if actual != (mapped, shard):
            collisions.add(owner)
            differences.append([key, actual, (mapped, shard)])

    source_names = {key.removeprefix("model.language_model.") for key in index["weight_map"]}
    fused_names = {owner + ".wire_bytes" for owner in targets}
    other = sorted((source_names | fused_names) - expected.keys())
    mappings = [[key, mapper._map_name_with_shard(key)] for key in other]
    encoded = json.dumps(mappings, separators=(",", ":")).encode()
    return {
        "gdn_owners": len(gdn),
        "gdn_name_checks": len(expected),
        "colliding_owners": len(collisions),
        "differences": differences,
        "other_names": len(other),
        "other_names_sha256": hashlib.sha256(encoded).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "index", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    report = check(json.loads(args.selection.read_bytes()), json.loads(args.index.read_bytes()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if (report["gdn_owners"], report["gdn_name_checks"], report["colliding_owners"]) != (60, 240, 0):
        raise ValueError(
            "{colliding_owners} of {gdn_owners} GDN owners collide "
            "in {gdn_name_checks} name checks".format(**report)
        )
    if args.baseline:
        before = json.loads(args.baseline.read_bytes())
        for field in ("other_names", "other_names_sha256"):
            if before[field] != report[field]:
                raise ValueError(f"Non-GDN mappings differ from the pinned image: {field}")
    print(json.dumps(report))
