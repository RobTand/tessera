"""Driver controls use the existing scientific dependency population."""
import json
import sys
from pathlib import Path
import pytest
from kda_probe_gate_support import _screen
from kda_probe_durability_support import observe_publication

from kda_probe_driver_support import load_probe


@pytest.fixture
def probe(monkeypatch):
    return load_probe(monkeypatch)


@pytest.mark.parametrize("failed_field", ["served", "fma", "ex2", "div", "missing", None])
def test_main_propagates_numerical_admission_failure(probe, monkeypatch, tmp_path, failed_field):
    result = _screen(probe, tmp_path)
    result["served_bit_equal_all"] = failed_field != "served"
    bad = {"fma": "mutant_two_roundings_per_tap", "div": "mutant_div_rn"}
    if failed_field in bad:
        result["mutants_seen"][bad[failed_field]] = False
    elif failed_field == "missing":
        result["mutants_seen"].pop("mutant_ex2_ftz")
    elif failed_field == "ex2":
        result["ex2_equivalence"]["raw_fp32_bits"][2][3] = 7053949
    monkeypatch.setattr(probe, "part_kdaptx", lambda _: result)
    monkeypatch.setattr(sys, "argv", ["mhc_probe.py", "--out", str(tmp_path),
                                      "--parts", "kdaptx", "--numerics-only"])
    rc = probe.main()
    saved = json.loads((tmp_path / "mhc_probe_numerics.json").read_text())
    assert saved["kdaptx"]["served_bit_equal_all"] == result["served_bit_equal_all"]
    assert saved["kdaptx"]["mutants_seen"] == result["mutants_seen"]
    assert (rc == 0) is (failed_field is None)


def test_failed_screen_stops_later_timing(probe, monkeypatch, tmp_path):
    result = {"served_bit_equal_all": False, "mutants_seen": {}}
    monkeypatch.setattr(probe, "part_kdaptx", lambda _: result)
    monkeypatch.setattr(probe, "part_kdafwd", lambda *_: pytest.fail("timing ran after failed numerics"))
    monkeypatch.setattr(sys, "argv", ["mhc_probe.py", "--out", str(tmp_path), "--parts", "kdaptx,kdafwd"])
    assert probe.main() != 0
    saved = json.loads((tmp_path / "mhc_probe.json").read_text())
    assert "kdafwd" not in saved


def test_ex2_intermediate_equivalence_is_distinct_from_output_mutation(probe, monkeypatch, tmp_path):
    """The authorized v2 contract needs an active, erased exponential mutation."""
    result = _screen(probe, tmp_path)
    monkeypatch.setattr(probe, "part_kdaptx", lambda _: result)
    monkeypatch.setattr(sys, "argv", ["mhc_probe.py", "--out", str(tmp_path),
                                      "--parts", "kdaptx", "--numerics-only"])
    assert probe.main() == 0
    saved = json.loads((tmp_path / "mhc_probe_numerics.json").read_text())
    assert saved["kdaptx"]["mutants_seen"]["mutant_ex2_ftz"] is False
    assert saved["kdaptx"]["ex2_equivalence"]["ex2"]["bits_differing"] == 1


def test_publish_progress_waits_for_complete_durable_result(probe, monkeypatch, tmp_path):
    events = observe_publication(probe, monkeypatch)
    path = tmp_path / "mhc_probe.json"
    monkeypatch.setattr(probe, "part_kdafwd", lambda *_: {"cells": [{"completed_calls": 7}]})
    monkeypatch.setattr(sys, "argv", ["mhc_probe.py", "--out", str(tmp_path), "--parts", "kdafwd"])

    def commit(units, phase):
        assert units == 1 and phase == "publish"
        saved = json.loads(path.read_text())
        assert saved["meta"]["utc_end"] >= saved["meta"]["utc_start"]
        assert saved["meta"]["power_sampler"] == "test"
        assert saved["kdafwd"]["cells"] == [{"completed_calls": 7}]
        assert "netdata" in saved
        assert events == ["file", "replace", "directory"]
        events.append("progress")

    import tessera._dev.durable_progress as durable
    monkeypatch.setattr(durable, "emit", commit)
    assert probe.main() == 0
    assert events == ["file", "replace", "directory", "progress"]


@pytest.mark.parametrize("mode", ["ncu", "normal", "numerics"])
def test_source_guard_precedes_every_publication(probe, monkeypatch, tmp_path, mode):
    monkeypatch.setattr(probe, "harness_source_identity_matches", lambda *a, **k: False)
    monkeypatch.setattr(sys.modules["conv_gate"], "harness_source_identity_matches", lambda *a, **k: False)
    monkeypatch.setattr(probe, "part_ncu", lambda *a: {})
    monkeypatch.setattr(probe, "part_onorm", lambda *a: {})
    args = ["mhc_probe.py", "--out", str(tmp_path), "--parts", "onorm"]
    if mode == "ncu": args.append("--ncu")
    if mode == "numerics": args.append("--numerics-only")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(RuntimeError, match="source|owner|harness"):
        probe.main()
    assert not list(tmp_path.glob("mhc_probe*.json")), "drifted evidence was published"


def test_source_guard_rejects_foreign_cached_owner_origins(probe, monkeypatch, tmp_path):
    gate = sys.modules["conv_gate"]
    progress = sys.modules["conv_progress"]
    actual = Path(probe.__file__).resolve().parents[1]
    foreign = tmp_path / "foreign"
    for name in gate.SOURCE_OWNERS:
        target = foreign / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((actual / name).read_bytes())
    monkeypatch.setattr(gate, "__file__", str(foreign / "kda/conv_gate.py"))
    monkeypatch.setattr(progress, "__file__", str(foreign / "kda/conv_progress.py"))
    monkeypatch.setattr(probe, "part_ncu", lambda *a: {})
    monkeypatch.setattr(sys, "argv", ["mhc_probe.py", "--out", str(tmp_path / "output"), "--ncu"])
    with pytest.raises(RuntimeError, match="origin"):
        probe.main()
    assert not list((tmp_path / "output").glob("mhc_probe*.json"))
