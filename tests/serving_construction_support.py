"""Shared fixtures for serving construction tests."""
from __future__ import annotations
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def _census_module():
    """The census tool, loaded by path: its top level is stdlib-only by design."""
    import importlib.util
    path = ROOT / "tools" / "tessera_construction_census.py"
    spec = importlib.util.spec_from_file_location("tessera_construction_census", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
