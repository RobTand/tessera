from pathlib import Path


def test_handoff_records_open_duties_and_missing_receipts():
    root = Path(__file__).resolve().parents[1]
    record = (root / "docs/handovers/issue1418-handoff.md").read_text(encoding="utf-8")
    for entry in (
        "O5/O4/O6 and W18/image-X execution owner: Unverified.",
        "Current artifact tuple: Unverified.",
        "Current exact-tuple authorization: Not established.",
        "Both-rank census: Unavailable to this handoff.",
        "Lifecycle/resource accounting: Unavailable to this handoff.",
        "Real-wire numerical/G3 v2 results: Unavailable to this handoff.",
        "D41 matched-byte profiles: Unavailable to this handoff.",
        "Aligned both-device power/workJ: Unavailable to this handoff.",
        "Publication on tessera#1418: Open.",
    ):
        assert entry in record, f"The handoff must include this entry: {entry}"
