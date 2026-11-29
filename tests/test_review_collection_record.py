from pathlib import Path


def test_review_collection_record():
    record = (
        Path(__file__).parent.parent / "docs/measurements/issue1264-review-collection.md"
    ).read_text(encoding="utf-8")
    assert (
        "Identify the actual failed review environment and collection traceback "
        "before you commission a repair to the environment or source code."
    ) in record
    assert (
        "Rerun the reviewer checks in a Python environment "
        "with pytest, torch, numpy and safetensors."
    ) in record
    assert (
        "If collection still fails, provide the full collection traceback and resolved interpreter."
    ) in record
