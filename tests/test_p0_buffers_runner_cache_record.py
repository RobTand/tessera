from pathlib import Path


def test_p0_buffers_runner_cache_record():
    record = (
        Path(__file__).parent.parent / "docs/measurements/p0-buffers-runner-cache-decision.md"
    ).read_text(encoding="utf-8")
    assert "Use only an already verified retained `p0_buffers` selection." in record
    assert "The selection must match the current source, toolchain and input identities." in record
    assert "Return to the coordinator for #1314 disposition before another runtime campaign." in record
