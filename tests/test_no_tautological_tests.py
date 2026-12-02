import ast
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import _tautology


def _source_paths(root):
    manifest = ast.parse((root / "BUILD.bazel").read_bytes(), filename="tests/BUILD.bazel")
    paths = {
        path
        for rule in ast.walk(manifest)
        if isinstance(rule, ast.Call) and isinstance(rule.func, ast.Name)
        and rule.func.id == "ts_py_library"
        for field in rule.keywords if field.arg == "srcs"
        for path in ast.literal_eval(field.value)
        if path.endswith(".py")
    }
    if not paths:
        pytest.fail("tests/BUILD.bazel: empty Python source inventory", pytrace=False)
    if (root.parent / ".git").exists():
        listed = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "tests"],
            cwd=root.parent,
        )
        paths.update(os.fsdecode(path).removeprefix("tests/") for path in listed.split(b"\0")
                     if path.endswith(b".py"))
    return paths


def _parse_source(source, path):
    filename = f"tests/{path}"
    try:
        compile(source, filename, "exec", dont_inherit=True)
        return ast.parse(source, filename=filename)
    except (SyntaxError, ValueError) as error:
        pytest.fail(f"tests/{path}: {type(error).__name__}: {error}", pytrace=False)


def _scan_tests(root):
    paths = _source_paths(root)
    expected = {path for path in paths if PurePosixPath(path).name.startswith("test_")
                or path.endswith("_test.py")}
    if not expected:
        pytest.fail("tests/BUILD.bazel: empty test source inventory", pytrace=False)
    for path in sorted(paths):
        file = root / path
        try:
            if not stat.S_ISREG(file.stat().st_mode):
                pytest.fail(f"tests/{path}: expected a regular Python source", pytrace=False)
            source = file.read_text(encoding="utf-8")
        except FileNotFoundError:
            pytest.fail(f"tests/{path}: missing expected Python source", pytrace=False)
        except (OSError, UnicodeDecodeError) as error:
            pytest.fail(f"tests/{path}: {type(error).__name__}: {error}", pytrace=False)
        if path not in expected:
            _parse_source(source, path)

    scanned = set()

    def parse(source, *, filename):
        tree = _parse_source(source, filename)
        scanned.add(filename)
        return tree

    # Record successful parses in SB156 without replacing the process-wide parser.
    with patch.object(_tautology, "ast", SimpleNamespace(**(vars(ast) | {"parse": parse}))):
        findings = _tautology.scan(root)
    if absent := expected - scanned:
        lines = (f"tests/{path}: not scanned by SB156" for path in sorted(absent))
        pytest.fail("\n".join(lines), pytrace=False)
    return findings


def test_suite_has_no_tautologies():
    findings = _scan_tests(Path(__file__).absolute().parent)
    if findings:
        lines = (f"tests/{item.path}:{item.line}: {item.test}: {item.rule}" for item in findings)
        pytest.fail("Tautological tests (D-32):\n" + "\n".join(lines), pytrace=False)


@pytest.mark.parametrize(("defect", "message"), [
    ("missing", r"tests/test_probe\.py: missing"),
    ("skipped", r"tests/test_probe\.py: not scanned"),
    ("syntax", r"tests/test_probe\.py: SyntaxError"),
    ("compile", r"tests/test_probe\.py: SyntaxError: 'break' outside loop"),
    ("encoding", r"tests/test_probe\.py: UnicodeDecodeError"),
    ("unreadable", r"tests/test_probe\.py: PermissionError"),
    ("empty", r"empty Python source inventory"),
    ("empty_checkout", r"empty Python source inventory"),
])
def test_suite_guard_requires_complete_source(tmp_path, monkeypatch, defect, message):
    root = tmp_path / "tests"
    root.mkdir()
    build = root / "BUILD.bazel"
    build.write_text('ts_py_library(name="probe", srcs=["test_probe.py"])\n')
    source = root / "test_probe.py"
    source.write_text("def test_probe():\n    assert int('1') == 1\n")
    if defect == "empty_checkout":
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "--", "tests/test_probe.py"], cwd=tmp_path, check=True)
    monkeypatch.setitem(globals(), "__file__", str(root / Path(__file__).name))
    test_suite_has_no_tautologies()

    if defect == "missing":
        source.unlink()
    elif defect == "skipped":
        parent = tmp_path / "venv"
        parent.mkdir()
        root = root.rename(parent / root.name)
        monkeypatch.setitem(globals(), "__file__", str(root / Path(__file__).name))
    elif defect == "syntax":
        source.write_text("def test_probe(:\n")
    elif defect == "compile":
        source.write_text("def test_probe():\n    break\n")
    elif defect == "encoding":
        source.write_bytes(b"\xff")
    elif defect == "unreadable":
        read_text = Path.read_text

        def denied(path, *args, **kwargs):
            if path == source:
                raise PermissionError("fixture denies read")
            return read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", denied)
    else:
        build.write_text("")

    with pytest.raises(pytest.fail.Exception, match=message):
        test_suite_has_no_tautologies()
