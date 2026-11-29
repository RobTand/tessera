from pathlib import Path


def test_kda_decision_record():
    record = (
        Path(__file__).resolve().parents[1]
        / "docs/measurements/2026-09-28-glm53-nope-graphs-508.md"
    ).read_text(encoding="utf-8")
    assert "vLLM maintainers own the KDA state defect." in record
    assert "Tessera allows one-token prompts but does not guarantee repeatable output." in record
    assert (
        "Exclude one-token prompts from strict equality suites until upstream fixes the defect."
        in record
    )
    assert "Reproduce the defect on upstream vLLM main through PrismaBuild." in record
    assert "Report the defect to vLLM with GPU serving evidence." in record
