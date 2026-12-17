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
ENCODER_ALLOWLIST = 'tests/encoder_boundary_allowlist.txt'
ALLOWLISTS = (
    'tests/standalone_boundary_allowlist.txt',
    ENCODER_ALLOWLIST,
)
CLASSIFICATION_KINDS = frozenset({'l2', 'mixed', 'dev'})


def allowlist_policy(root, base):
    """Refuse an allowlist that gains a line, goes missing, or drops a classification for an unchanged file.

    A file ``base`` lacks is unchecked.
    """
    def git(*args, check=True):
        return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=check)
    # Check the commit separately: an unavailable base is not a new file.
    if git('cat-file', '-e', f'{base}^{{commit}}', check=False).returncode:
        raise SystemExit('boundary allowlist base commit is unavailable: ' + base)
    for rel in ALLOWLISTS:
        if not git('ls-tree', base, '--', rel).stdout.strip():
            continue
        target = root / rel
        if target.is_symlink() or not target.is_file():
            raise SystemExit(f'shrink-only boundary allowlist is missing: {rel}')
        raw_prev = subprocess.run(['git', 'show', f'{base}:{rel}'], cwd=root, capture_output=True, check=True).stdout
        prev_counts = Counter(raw_prev.decode('utf-8').splitlines())
        curr_counts = Counter(target.read_bytes().decode('utf-8').splitlines())
        # A multiset: one more copy of an allowed line is a new occurrence.
        if curr_counts - prev_counts:
            raise SystemExit(f'shrink-only boundary allowlist grew: {rel}')
        if rel != ENCODER_ALLOWLIST:
            continue
        # Removing an l2/mixed/dev line without deleting or editing its source silently converts it to Layer 1.
        for line in sorted(prev_counts - curr_counts):
            if line.startswith('#'):
                continue
            fields = line.split('\t')
            if len(fields) != 3 or fields[1] not in CLASSIFICATION_KINDS:
                continue
            path, kind = fields[0], fields[1]
            candidate = root / path
            if not candidate.exists() and not candidate.is_symlink():
                continue
            old_blob = git('rev-parse', f'{base}:{path}', check=False)
            if old_blob.returncode != 0:
                continue
            if candidate.is_symlink():
                raise SystemExit(
                    f'shrink-only boundary allowlist removed {kind} classification for symlinked file: {path}')
            if candidate.is_file():
                new_blob = git('hash-object', '--', path, check=False)
                if new_blob.returncode == 0 and new_blob.stdout.strip() == old_blob.stdout.strip():
                    raise SystemExit(
                        f'shrink-only boundary allowlist removed {kind} classification for unchanged file: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--allowlist-only', action='store_true')
    args = parser.parse_args()
    allowlist_policy(ROOT, args.base)
    if args.allowlist_only:
        print('GATE_ALLOWLIST_PASS')
        return 0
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
