from pathlib import Path

import pytest

from _tautology import scan


def test_suite_has_no_tautologies():
    findings = scan(Path(__file__).absolute().parent)
    if findings:
        lines = (f"tests/{item.path}:{item.line}: {item.test}: {item.rule}" for item in findings)
        pytest.fail("Tautological tests (D-32):\n" + "\n".join(lines), pytrace=False)
