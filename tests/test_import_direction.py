"""Imports point from the slow layers to the fast ones, never back (#1588).

Every Bazel test depends on the Tessera package initializer because
tests/conftest.py imports tessera._dev modules. Tests that need wire
artifact fixtures import them directly. These checks read the source,
including imports inside functions and module __getattr__ hooks.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: The modules the pure job proves import without torch (tools/ci/gate_boundary.py).
BYTE_LAYER = ('alphabet', 'canonical', 'container', 'errors', 'exact', 'grammar', 'layout', 'manifest',
              'planes', 'provenance', 'trellis')


def imported(module):
    """Every tessera module a module names in an import statement, anywhere in it."""
    tree = ast.parse((ROOT / 'src/tessera' / f'{module}.py').read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.removeprefix('tessera.') for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = (node.module or '') if node.level else (node.module or '').removeprefix('tessera')
            base = base.lstrip('.')
            names |= {f'{base}.{alias.name}'.strip('.') if base else alias.name for alias in node.names}
            if base:
                names.add(base)
    return names


def test_the_byte_layer_names_no_cutter():
    """tessera.slicing needs torch and the encoder; the byte layer re-exporting
    it lazily put the encoder, export and serving stack under every test."""
    offenders = {module: sorted(name for name in imported(module) if name.split('.')[0] == 'slicing')
                 for module in BYTE_LAYER}
    assert {module: names for module, names in offenders.items() if names} == {}


def test_the_encoder_names_no_identity_built_from_it():
    """tessera.encoder_identity runs the exporter, and so the encoder, to
    compute the encoder's identity. The encoder asking it whether that build
    was running closed an import cycle through export and the serving stack;
    it asks tessera.fixture_build instead."""
    assert 'encoder_identity' not in {name.split('.')[0] for name in imported('encode')}
