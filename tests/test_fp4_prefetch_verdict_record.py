from pathlib import Path


def test_fp4_prefetch_verdict_record():
    record = (
        Path(__file__).resolve().parents[1]
        / "docs/measurements/2026-11-30-fp4-activation-prefetch-verdict.md"
    ).read_text(encoding="utf-8")
    for item in ("W1", "W2", "W3", "Latency", "Energy"):
        assert f"| {item} | incomplete/HOLD |" in record
    assert "C5 and k4/#1216: incomplete/HOLD" in record
    assert "2d64996bebf43120a3810e6246b90c436069a1ded54d198a208cb533108f83e0" not in record
    assert "Exclude the historical CPU controls from the verdict." in record
    assert "The W1 CPU controls stay incomplete/HOLD." in record
    assert "W3's measurement document is not available in this checkout." in record
    assert "PR #929 does not support closure." in record
