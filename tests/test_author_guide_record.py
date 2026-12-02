from pathlib import Path


def test_author_guide_has_flake_prevention_sections():
    path = Path(__file__).resolve().parents[1] / "docs/test-author-guide.md"
    guide = path.read_text(encoding="utf-8")
    assert {
        "## Control timing",
        "## Isolate test inputs",
        "## Set resource limits",
        "## Prove the repair",
    }.issubset(guide.splitlines())
