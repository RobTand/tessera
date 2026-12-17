"""The no-torch lane's shrink-only allowlist check: each boundary allowlist only loses lines against its base."""
import importlib.util
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
STANDALONE = 'tests/standalone_boundary_allowlist.txt'
ENCODER = 'tests/encoder_boundary_allowlist.txt'


@pytest.fixture
def boundary():
    spec = importlib.util.spec_from_file_location('gate_boundary', ROOT / 'tools/ci/gate_boundary.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _commit(root, files):
    """A repository whose HEAD commits `files` (path -> text) and whose HEAD~1 holds none of them."""
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid', *args],
                       cwd=root, check=True)

    git('init', '-q')
    git('commit', '-qm', 'no allowlist', '--allow-empty')
    for rel, text in files.items():
        (root / rel).parent.mkdir(exist_ok=True)
        (root / rel).write_text(text)
    git('add', '.')
    git('commit', '-qm', 'base')


def test_both_boundary_allowlists_are_gated(boundary):
    assert boundary.ALLOWLISTS == (STANDALONE, ENCODER)


def test_boundary_allowlist_fails_closed_without_its_base_commit(tmp_path, boundary):
    _commit(tmp_path, {STANDALONE: 'a\n'})
    (tmp_path / ENCODER).write_text('x\n')
    boundary.allowlist_policy(tmp_path, 'HEAD')  # The encoder allowlist is new since this base.
    (tmp_path / STANDALONE).write_text('a\nb\n')
    boundary.allowlist_policy(tmp_path, 'HEAD~1')  # Both files are new since this base.
    with pytest.raises(SystemExit, match=f'grew: {STANDALONE}'):
        boundary.allowlist_policy(tmp_path, 'HEAD')
    with pytest.raises(SystemExit, match='unavailable'):
        boundary.allowlist_policy(tmp_path, '0' * 40)


@pytest.mark.parametrize('rel', [STANDALONE, ENCODER], ids=['standalone', 'encoder'])
@pytest.mark.parametrize('after', ['a\na\n', 'a-edited\n', 'a\nb\n'], ids=['duplicate', 'edited', 'added'])
def test_an_allowlist_that_gains_a_line_fails_by_name(tmp_path, boundary, rel, after):
    _commit(tmp_path, {STANDALONE: 'a\n', ENCODER: 'a\n'})
    (tmp_path / rel).write_text(after)
    with pytest.raises(SystemExit, match=f'grew: {rel}'):
        boundary.allowlist_policy(tmp_path, 'HEAD')


@pytest.mark.parametrize('before, after', [('a\nb\n', 'a\n'), ('a\na\n', 'a\n'), ('a\n', '')],
                         ids=['line', 'duplicate', 'all'])
def test_an_allowlist_that_loses_lines_passes(tmp_path, boundary, before, after):
    _commit(tmp_path, {STANDALONE: before, ENCODER: before})
    for rel in (STANDALONE, ENCODER):
        (tmp_path / rel).write_text(after)
    boundary.allowlist_policy(tmp_path, 'HEAD')


@pytest.mark.parametrize('rel', [STANDALONE, ENCODER], ids=['standalone', 'encoder'])
def test_a_deleted_allowlist_fails_closed(tmp_path, boundary, rel):
    _commit(tmp_path, {STANDALONE: 'a\n', ENCODER: 'a\n'})
    (tmp_path / rel).unlink()
    with pytest.raises(SystemExit, match=f'missing: {rel}'):
        boundary.allowlist_policy(tmp_path, 'HEAD')
