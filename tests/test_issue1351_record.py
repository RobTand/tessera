from pathlib import Path


def test_issue1351_records_open_decision_and_pending_measurements():
    record = (
        Path(__file__).resolve().parents[1]
        / "docs/measurements/issue1351-gb10-measurement-scope.md"
    ).read_text(encoding="utf-8")
    assert "The external execution and network owner is still unknown." in record
    assert "Issue 1351 reports the following unverified results:" in record
    assert "URLError [Errno 101] Network is unreachable" in record
    assert "a6d47d79c6e147ccd9ef033f497fcd7344044276e4b6488c6d26cf1ba29d5f0e" in record
    assert "Selected-lane before/after measurements: pending." in record
    assert "Controlled limiter experiment: pending." in record
