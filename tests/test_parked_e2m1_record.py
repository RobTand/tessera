from pathlib import Path


def test_parked_e2m1_record():
    root = Path(__file__).resolve().parents[1]
    record = (root / "docs/measurements/2026-10-09-690-gpu-gate.md").read_text(encoding="utf-8")
    assert "E4M3_K1 is the sole family on the release path." in record
    assert "Only a new Rob decision can unpark the lane." in record
    assert "No GPU run starts in tessera#1149." in record
    assert "No benchmark rule returns in tessera#1149." in record
