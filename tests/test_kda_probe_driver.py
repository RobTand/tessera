"""Driver controls use the existing scientific dependency population."""
import contextlib
import importlib.util
import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace as NS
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


# --- CPU policy checks for stock timing metadata; no CUDA execution is claimed ---


@pytest.fixture
def stock_standins(probe, monkeypatch, tmp_path):
    binary = tmp_path / "stock.so"
    binary.write_bytes(b"CPU identity fixture")
    leaf = NS(__file__=str(binary))
    parent = NS(_flashkda_C=leaf)
    monkeypatch.setitem(sys.modules, "vllm", parent)
    monkeypatch.setitem(sys.modules, "vllm._flashkda_C", leaf)
    monkeypatch.setattr(probe.torch, "Generator", lambda **_: NS(manual_seed=lambda _: None))
    monkeypatch.setattr(probe.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(probe.torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(probe.torch.cuda, "get_device_properties", lambda _: NS(multi_processor_count=48))
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(probe.torch.cuda, "CUDAGraph", lambda: NS(replay=lambda: None))
    monkeypatch.setattr(probe.torch.cuda, "graph", lambda _: contextlib.nullcontext())

    def call(*_):
        fn = lambda: None
        fn.workspace_bytes = 14598144  # native query stand-in, includes extra varlen tile
        fn.resident_bytes = 100 << 20
        return fn

    monkeypatch.setattr(probe, "kdafwd_call", call)
    monkeypatch.setattr(probe, "kda_steady", lambda *a: {"interval_unix": [0, 1], "graph_ms_per_call": 1.0}, raising=False)
    monkeypatch.setattr(probe, "kda_raw_netdata", lambda *a: {}, raising=False)
    monkeypatch.setattr(probe, "kda_commit", lambda *a: None, raising=False)
    args = NS(out=str(tmp_path), kda_tokens=[512], kda_heads=[32], kda_state_dtypes=["float32"],
              kda_netdata_hosts=["sparky=sparky", "sparklina=sparklina"], kda_rounds=1,
              kda_warm_s=1, kda_steady_s=1, reps=1)
    sampler = NS(window=lambda *a: {"mean_w": 10}, samples=[])
    return probe, args, sampler


@pytest.mark.parametrize("fault", ["missing_prepare", "multiple_prepare", "missing_recurrence", "multiple_recurrence"])
def test_stock_profile_refuses_absent_or_ambiguous_kernel(stock_standins, monkeypatch, fault):
    probe, args, sampler = stock_standins
    kernels = {"_flash_kda_fwd_prepare<stock>": {"mean_us": 10},
               "_flash_kda_fwd_recurrence<stock>": {"mean_us": 20}}
    role = "prepare" if "prepare" in fault else "recurrence"
    if fault.startswith("missing"):
        kernels.pop(f"_flash_kda_fwd_{role}<stock>")
    else:
        kernels[f"_flash_kda_fwd_{role}<other>"] = {"mean_us": 12}

    def profile(fn, reps, trace=None):
        if trace:
            trace.write_bytes(b"CPU profile fixture")
        return kernels

    monkeypatch.setattr(probe, "kernel_device_us", profile)
    with pytest.raises(RuntimeError, match="ambiguous or absent"):
        probe.part_kdafwd(args, sampler)


def test_stock_workspace_comes_from_actual_allocation(stock_standins, monkeypatch):
    probe, args, sampler = stock_standins

    def profile(fn, reps, trace=None):
        if trace:
            trace.write_bytes(b"CPU profile fixture")
        return {"_flash_kda_fwd_prepare<stock>": {"mean_us": 10},
                "_flash_kda_fwd_recurrence<stock>": {"mean_us": 20}}

    monkeypatch.setattr(probe, "kernel_device_us", profile)
    out = probe.part_kdafwd(args, sampler)
    cell = out["cells"][0]
    assert cell.get("workspace_bytes_per_copy", cell.get("workspace_bytes")) == 14598144


def test_stock_source_guard_precedes_partial_progress(stock_standins, monkeypatch):
    probe, args, sampler = stock_standins
    published = []
    monkeypatch.setattr(probe, "kda_commit", lambda *a: published.append(a))
    monkeypatch.setattr(probe, "harness_source_identity_matches", lambda *a, **k: False)
    monkeypatch.setattr(sys.modules["conv_gate"], "harness_source_identity_matches", lambda *a, **k: False)
    def profile(fn, reps, trace=None):
        trace.write_bytes(b"CPU profile fixture")
        return {"_flash_kda_fwd_prepare<stock>": {"mean_us": 10},
                "_flash_kda_fwd_recurrence<stock>": {"mean_us": 20}}
    monkeypatch.setattr(probe, "kernel_device_us", profile)
    with pytest.raises(RuntimeError, match="source|owner|harness"):
        probe.part_kdafwd(args, sampler)
    assert not published


# --- CPU ordering controls: durable published names must precede PB progress ---
# The publication order itself (file, replace, directory, then progress) is
# pinned through the real ``kda_commit`` by
# ``test_publish_progress_waits_for_complete_durable_result`` above.


@pytest.fixture
def progress():
    path = Path(__file__).resolve().parents[1] / "experiments/kda/conv_progress.py"
    spec = importlib.util.spec_from_file_location("kda_conv_progress_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_directory_sync_failure_refuses_progress(progress, monkeypatch, tmp_path):
    fsync = progress.os.fsync
    published = []

    def sync_or_fail(fd):
        if stat.S_ISDIR(progress.os.fstat(fd).st_mode):
            raise OSError("directory persistence failed")
        return fsync(fd)

    monkeypatch.setattr(progress.os, "fsync", sync_or_fail)
    import tessera._dev.durable_progress as durable
    monkeypatch.setattr(durable, "emit", lambda *a: published.append(a))
    with pytest.raises(OSError, match="directory persistence failed"):
        progress.kda_commit({"cells": [{}]}, tmp_path / "kdafwd_partial.json", 1)
    assert not published
