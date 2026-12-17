#!/usr/bin/env python3
"""The hosted no-torch lane's import, denylist, allowlist and package proofs."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ALLOWLISTS = (
    'tests/standalone_boundary_allowlist.txt',
    'tests/encoder_boundary_allowlist.txt',
)


def allowlist_policy(root, base):
    """Refuse an allowlist that gains a line or goes missing against `base`. A file `base` lacks is unchecked."""
    def git(*args, check=True):
        return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=check)
    # Check the commit separately: an unavailable base is not a new file.
    if git('cat-file', '-e', f'{base}^{{commit}}', check=False).returncode:
        raise SystemExit('boundary allowlist base commit is unavailable: ' + base)
    for rel in ALLOWLISTS:
        if not git('ls-tree', base, '--', rel).stdout.strip():
            continue
        if not (root / rel).is_file():
            raise SystemExit(f'shrink-only boundary allowlist is missing: {rel}')
        previous = git('show', f'{base}:{rel}').stdout
        # A multiset: one more copy of an allowed line is a new occurrence.
        if Counter((root / rel).read_text(encoding='utf-8').splitlines()) - Counter(previous.splitlines()):
            raise SystemExit(f'shrink-only boundary allowlist grew: {rel}')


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
