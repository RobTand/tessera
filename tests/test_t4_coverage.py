"""Check the owner-derived PQ2364 coverage manifest."""

import hashlib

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


def test_window_plan_uses_the_producer_timing_keys():
    from experiments.t4_code import t4_coverage

    timing = t4_coverage.coverage_manifest()["producer_timing"]
    from experiments.t4_code import t4_fused_qualify as producer

    args = producer.build_parser().parse_args([*timing["argv"], "--out", "unused"])
    producer.validate_args(args)
    assert timing["case_keys"] == producer.requested_keys(args)
    assert len(timing["case_keys"]) == len(set(timing["case_keys"]))
    assert any("/mode1/" in key for key in timing["case_keys"])
    assert any("/router_input/" in key for key in timing["case_keys"])
    assert timing["residency"] == "resident"
    assert {"recorded_routing", "streamed_dense", "mixed_rungs"} <= timing["uncovered"].keys()


def test_window_plan_binds_the_applied_t8_gate():
    from experiments.t4_code import t4_coverage

    gate = t4_coverage.coverage_manifest()["producer_timing"]["t8_kill_gate"]
    from experiments.t4_code import t4_fused_qualify as producer

    cell = dict.fromkeys(gate["equal_fields"]["routed"], "same")
    cell.update(kind="mode1", serving_owner=True, eager_ok=True, graph_equal=True)
    baseline = dict(cell, format="T8", timing={
        execution: dict(median_ms=2.0, samples_ms=[2.0]) for execution in gate["executions"]})
    cell["timing"] = {"eager": {"median_ms": 3.0}, "graph": {"median_ms": 3.01}}
    comparison = producer.compare_t8_cell(cell, baseline)
    assert gate["max_t4_over_t8"] == comparison["eager"]["threshold"] == 1.5
    assert comparison["eager"]["pass_kill"]
    assert not comparison["graph"]["pass_kill"]
    with pytest.raises(ValueError, match="equal actual"):
        producer.compare_t8_cell(cell, dict(baseline, routing_weights_sha256="different"))


@pytest.mark.parametrize("name", ["geometry.json", "kernel.cubin"])
def test_pinned_evidence_refuses_links_and_tampered_bytes(tmp_path, name):
    from experiments.t4_code import t4_coverage

    trusted = b"retained bytes"
    digest = hashlib.sha256(trusted).hexdigest()
    directory = tmp_path / "primary"
    directory.mkdir()
    real = directory / name
    real.write_bytes(trusted)
    assert t4_coverage.read_pinned(real, digest) == trusted
    link = tmp_path / name
    link.symlink_to(real)
    with pytest.raises(ValueError, match="regular"):
        t4_coverage.read_pinned(link, digest)
    parent_link = tmp_path / "redirected"
    parent_link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(ValueError, match="regular"):
        t4_coverage.read_pinned(parent_link / name, digest)
    real.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="digest differs"):
        t4_coverage.read_pinned(real, digest)


def test_frozen_output_refuses_links_for_read_and_write(tmp_path):
    from experiments.t4_code import t4_coverage

    path = tmp_path / "coverage.json"
    output = {"cases": [128]}
    t4_coverage.write_frozen(path, output)
    before = t4_coverage.read_regular(path)
    assert t4_coverage.read_frozen_json(before) == output
    link = tmp_path / "reuse-plan.json"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular"):
        t4_coverage.read_regular(link)
    with pytest.raises(ValueError, match="regular"):
        t4_coverage.write_frozen(link, {"cases": [256]})
    assert link.is_symlink()
    assert path.read_bytes() == before
