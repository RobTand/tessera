"""Shared fixtures for serving parts tests."""
import json
import struct
from tessera import serving_parts as parts


def _tensor_file(path, names):
    header = {name: {"dtype": "BF16", "shape": [1],
                     "data_offsets": [2 * i, 2 * i + 2]}
              for i, name in enumerate(names)}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0" * len(names))
SHARD_A, SHARD_B = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"


def _fixture(tmp_path, two_shards=False, *, manifest_indent=None):
    """Two parts; with ``two_shards`` each part reads a different source shard."""
    source = tmp_path / "source"
    source.mkdir()
    names = ["model.layers.0.norm.weight", "model.layers.1.norm.weight", "lm_head.weight"]
    if two_shards:
        layout = {SHARD_A: [names[0], names[2]], SHARD_B: [names[1]]}
        for shard, held in layout.items():
            _tensor_file(source / shard, held)
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: shard for shard, held in layout.items() for name in held}}))
    else:
        _tensor_file(source / "model.safetensors", names)
    (source / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    inventory = parts.source_inventory(source)
    shared = {"code_sha256": "a" * 64, "runtime_image": "test/image@sha256:" + "b" * 64,
              "options": {"plan": {}}}
    paths = []
    for rank in range(2):
        path = tmp_path / f"part{rank}"
        path.mkdir()
        owned = [name for name in names if parts.partition_owner(name, 2) == rank]
        identity = {"source": parts.source_part_identity(source, {inventory[n] for n in owned}),
                    **shared}
        _tensor_file(path / "model.safetensors", owned)
        (path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: "model.safetensors" for name in owned}}))
        config = {"architectures": ["Example"], "quantization_config": {
            "quant_method": "tessera", "format": "mixed-precision", "config_groups": {},
            "ignore": [name.removesuffix(".weight") for name in owned]}}
        (path / "tessera_part_config.json").write_text(json.dumps(config))
        manifest = {"source": str(source), "git": "abc", "modules": {}, "requires_lanes": [],
                    "totals": {"passthrough_bytes": len(owned) * 2},
                    "routed_moe": {"quantized_stacks": [], "modules": [],
                                   "packed_source_tensors": 0, "unpacked_source_tensors": 0,
                                   "quantized_source_tensors": 0, "quantized_logical_units": 0},
                    "export_partition": {"schema": parts.SCHEMA, "index": rank, "count": 2,
                        "identity": identity, "source_tensors": owned,
                        "output_sha256": {"model.safetensors": parts.sha256_file(path / "model.safetensors")}}}
        (path / "tessera_serving_manifest.json").write_text(json.dumps(manifest, indent=manifest_indent))
        paths.append(path)
    return source, paths
