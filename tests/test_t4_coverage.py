"""Check the owner-derived PQ2364 coverage manifest."""

import pytest

pytest.importorskip("torch")

from tessera.alphabet import grid_for_name


def test_pq2364_coverage_freezes_the_owner_scope():
    from copy import deepcopy

    from experiments.t4_code import t4_coverage
    manifest = t4_coverage.coverage_manifest()
    t4_coverage.validate_coverage_manifest(manifest)
    grid = grid_for_name("E2M1x2")
    sources = manifest["families"][grid.name]
    assert sources["arity"] == grid.arity
    assert sources["lanes"]["served_window"]["D49"][-1] == 1024
    assert sources["lanes"]["historical_tcq"]["D49"][-1] == 896
    assert sources["lanes"]["recorded_dense_window"]["recipe"]["window_bits"] == 12
    assert sources["lanes"]["served_window"]["recipe"]["window_bits"] == 14
    assert {cell["M"] for cell in manifest["cells"]} == set(t4_coverage.MS)
    for field, replacement in (("M", True), ("mode", "unknown"), ("routing", "unknown")):
        forged = deepcopy(manifest)
        forged["cells"][0][field] = replacement
        with pytest.raises(ValueError, match="coverage"):
            t4_coverage.validate_coverage_manifest(forged)
