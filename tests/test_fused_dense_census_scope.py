from pathlib import Path


def test_fused_dense_census_scope_record():
    path = Path(__file__).resolve().parents[1] / "docs/design/native-census-planning.md"
    _, heading, record = path.read_text(encoding="utf-8").partition("## Current fused dense census scope")
    assert heading
    assert "A4 span-2 dense serving is retired" in record
    assert "BF16 fused window-GEMM remains selectable" in record
    assert "One BF16 dense artifact at q256 1024 on sm_121 in IMG-N, TP1, eager and resident." in record
    assert "Use M=1 for decode and M=64 for batch." in record
    assert "Do not assign the run before PrismaBuild admits it." in record
