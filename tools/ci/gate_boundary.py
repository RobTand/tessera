#!/usr/bin/env python3
"""The hosted no-torch lane's import, denylist, allowlist and package proofs."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST = 'tests/standalone_boundary_allowlist.txt'


def allowlist_policy(root, base):
    """Refuse an allowlist that grows against `base`. Only a file that `base` lacks is unchecked."""
    def git(*args, check=True):
        return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=check)
    # Check the commit separately: an unavailable base is not a new file.
    if git('cat-file', '-e', f'{base}^{{commit}}', check=False).returncode:
        raise SystemExit('boundary allowlist base commit is unavailable: ' + base)
    if git('ls-tree', base, '--', ALLOWLIST).stdout.strip():
        previous = git('show', f'{base}:{ALLOWLIST}').stdout
        if set((root / ALLOWLIST).read_text().splitlines()) - set(previous.splitlines()):
            raise SystemExit('shrink-only standalone boundary allowlist grew')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    allowlist_policy(ROOT, parser.parse_args().base)
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
    for name in ('alphabet', 'canonical', 'container', 'errors', 'exact', 'grammar',
                 'layout', 'manifest', 'planes', 'provenance', 'trellis'):
        importlib.import_module('tessera.' + name)
    importlib.import_module('conftest')
    assert 'torch' not in sys.modules, 'byte layer pulled torch into the no-torch process'
    assert 'tessera.slicing' not in sys.modules, 'layout eagerly imported its torch half'
    from tessera.provenance import assert_denylist_populated, Denylist
    from tessera.errors import ProvenanceError
    try:
        assert_denylist_populated(Denylist())
    except ProvenanceError:
        pass
    else:
        raise SystemExit('empty denylist silently certified everything')
    subprocess.run([sys.executable, '-m', 'build'], cwd=ROOT, check=True)
    wheels = sorted((ROOT / 'dist').glob('*.whl'))
    sdists = sorted((ROOT / 'dist').glob('*.tar.gz'))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit('expected exactly one wheel and one sdist')
    subprocess.run([sys.executable, 'tools/check_wheel.py', str(wheels[0]), str(sdists[0])],
                   cwd=ROOT, check=True)
    print('GATE_BOUNDARY_PASS: allowlist, imports, empty denylist, wheel and sdist')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
