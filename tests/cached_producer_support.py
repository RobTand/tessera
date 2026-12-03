"""Shared cached-unit wires and identities."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import shutil
import importlib
from pathlib import Path

import pytest
import torch

from tessera.alphabet import E4M3_GRID
from tessera.container import parse, serialize
from tessera.export import encode_linear


ROOT = Path(__file__).resolve().parents[1]


STACK = "model.layers.2.feed_forward.experts"


TENSOR = STACK + ".0.w1.weight"


UNIT = TENSOR.removesuffix(".weight")


DIM = 128


def _api():
    return importlib.import_module("tessera.cached_unit")


def _exporter():
    return importlib.import_module("tessera.export_serving")


@pytest.fixture(scope="module")
def encoded():
    weight = torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(183)).bfloat16()
    unit = encode_linear(weight.float(), grid=E4M3_GRID, q256=1024,
                         name=TENSOR, verify=False)
    return weight, unit.blob


def with_unit_id(blob, unit_id):
    """Build a fixture for a different projection with the same payload."""
    artifact = parse(blob)
    branch = replace(artifact.manifest.branch, unit_id=unit_id)
    return serialize(replace(artifact.manifest, branch=branch), artifact.plane_region)


def _projection():
    return {"tensor": TENSOR, "source_tensor": TENSOR,
            "source_layout": "unpacked_per_expert", "expert": 0,
            "source_slice": {"expert": 0, "selector": "whole", "transpose": False},
            "projection": "gate_proj", "group": "w13", "rows": DIM, "cols": DIM}


def _record(encoded, activation=None):
    api = _api()
    weight, blob = encoded
    identity = api.unit_input_identity(weight, _projection(), E4M3_GRID, 1024,
                                       activation=activation)
    return api.make_unit_record(blob, identity, filename="unit.tessera"), identity


def _distinct_producer(tmp_path, *, escape=False):
    """A real package with a changed serving-only file and the same wire owner."""
    package = tmp_path / "src/tessera"
    copied = []

    def copy_source(src, dst):
        path = Path(shutil.copy2(src, dst))
        if path.suffix in {".py", ".cu", ".cuh", ".cpp", ".h"}:
            copied.append(path)
        return path

    shutil.copytree(ROOT / "src/tessera", package, copy_function=copy_source,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    route = package / "serving/scheme.py"
    route.write_bytes(route.read_bytes() +
                      f"\n# historical package source seal: {tmp_path.name}\n".encode())
    if escape:
        cached = package / "cached_unit.py"
        cached.write_bytes(cached.read_bytes() + b"\nimport tessera.serving.scheme\n")
    digest = hashlib.sha256()
    for path in sorted(copied):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return package, digest.hexdigest()
