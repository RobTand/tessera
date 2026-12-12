"""The no-torch lane's shrink-only allowlist check fails closed without its base commit."""
import importlib.util
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_boundary_allowlist_fails_closed_without_its_base_commit(tmp_path):
    spec = importlib.util.spec_from_file_location('gate_boundary', ROOT / 'tools/ci/gate_boundary.py')
    boundary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boundary)

    def git(*args):
        subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid', *args],
                       cwd=tmp_path, check=True)

    git('init', '-q')
    git('commit', '-qm', 'no allowlist', '--allow-empty')
    path = tmp_path / boundary.ALLOWLIST
    path.parent.mkdir()
    path.write_text('a\n')
    git('add', '.')
    git('commit', '-qm', 'base')
    boundary.allowlist_policy(tmp_path, 'HEAD')
    path.write_text('a\nb\n')
    boundary.allowlist_policy(tmp_path, 'HEAD~1')  # The file is new since this base.
    with pytest.raises(SystemExit, match='grew'):
        boundary.allowlist_policy(tmp_path, 'HEAD')
    with pytest.raises(SystemExit, match='unavailable'):
        boundary.allowlist_policy(tmp_path, '0' * 40)
