"""A population already names its producer; unrelated history is irrelevant."""
from suite_flux_fixtures import NativeJobs, _module
from pathlib import Path
from tests.merge_suite_support import _population


def test_resume_does_not_scan_unrelated_finished_actions(tmp_path, monkeypatch):
    original = Path.glob
    def bounded(path, pattern):
        if path.name in ("done", "failed") and pattern == "*.json":
            raise AssertionError("resume scanned unrelated completed actions")
        return original(path, pattern)
    monkeypatch.setattr(Path, "glob", bounded)
    module = _module()
    jobs = NativeJobs(module, monkeypatch)
    jobs.add(tmp_path, "x86", _population("x86")["surface"])
    record = module._resume("x86", module.ARMS["x86"], tmp_path)
    assert record["exit_status_observed"] is True
    assert record["returncode"] == 0
