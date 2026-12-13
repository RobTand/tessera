"""Repository-wide directory-read census requires the runner's complete Git checkout."""
import ast
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from tessera._dev.source_dependencies import (
    RUST_SCANNER, _from_reply, _python_scan, _rust_binary, _rust_scan, _Scanner, _scan_facts, scan_files)

ROOT = Path(__file__).resolve().parents[1]


# Issue 1014 classifies every site in docs/reports/unnamed-directory-reads-1014.md.
# select() measured 115 modules and 169 sites on base 83a1f38c4965.
# Literal loop alternatives name the conftest's three import roots, so the
# measured ceiling now holds at 114 modules and 168 sites.
# Runtime parameters, external box paths, and temporary test fixtures retain
# the accepted unnamed-base limit. A new read must name its base or raise
# both relevant limits here with its reason (PB1496).
# The endpoint producer consumes the loader's file list and adds no directory read.
# graph_equality.load_arm adds one class-2 runtime-parameter site: directory.iterdir()
# enumerates caller-supplied receipt evidence to reject extra as well as missing raw
# cases. It has no fixed repository base; keep it reported, not guessed or hidden.
# docs/reports/unnamed-directory-reads-1014.md records this justified increment.
# The Bazel test runner (#1589) adds two more class-2 runtime-parameter sites:
# tools/bazel/runtime.py globs the per-test venv it creates under TEST_TMPDIR
# for its site-packages, and tools/bazel/python_runner.py lists the trace
# records each traced process writes to a directory under TEST_TMPDIR. Both
# directories exist only at run time; neither has a repository base.
# tessera#1701 deleted guarded_reexport, whose ast.parse call marked the resolver as
# source-executing, so its existing caller-based reads now count: source_dependencies.py
# uses base.glob and os.scandir. ast.walk no longer counts as a directory walk.
# tessera#1877 tightens the ceiling to the exact post-#1815/#2008 count on 5e9f33153
# (116 modules, 168 sites). Since #1701 (117/172): #1815 (#1804) marked
# serving_parts.py source-executing (-1/-5) and five other modules became
# source-executing (kernel_window_gemv.py, routed_fused.py,
# value_prefetch_numeric.py, tessera_attest.py, test_producer_plan_public.py; -5/-6),
# while #1799 split checkpoint_identity.py out of serving_parts.py (+1/+0),
# #1848 added the first unnamed read in tools/check_wheel.py (+1/+1), #1866 added
# a site in tests/test_serving_plan_schema.py (+0/+1), #1839 added the first
# unnamed reads in tests/test_mla_build_reuse.py (+1/+2), #1936 added the first
# unnamed reads in tools/ci/bazel_gate.py (+1/+2), and #1970 added
# experiments/fp4_reeval/export_lfm_experts.py (+1/+1).
_UNNAMED_DIRECTORY_READ_MODULES = 116
_UNNAMED_DIRECTORY_READ_SITES = 168


def _unnamed_directory_reads(root):
    """{path: lines} of each tracked module's directory reads whose base nothing names.

    A module that runs source, itself or through an imported helper, keeps
    such a read as a wildcard, so it is not listed. Every dotted suffix of a
    module's name resolves to it, as the import roots on sys.path allow.
    """
    scanned = scan_files(root, *_repository_modules(root), lambda path: ast.parse(path.read_text()))
    return {path.relative_to(root).as_posix(): scan.unnamed for path, scan in scanned.items() if scan.unnamed}


def _repository_modules(root):
    """Each tracked module's name, and the paths each dotted suffix can name."""
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--', '*.py'], cwd=root).decode().split('\0')[:-1]
    names, spellings = {}, defaultdict(set)
    for relative in tracked:
        path = root / relative
        parts = list(Path(relative).with_suffix('').parts)
        parts = parts[1:] if parts[0] == 'src' else parts
        names[path] = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        for start in range(len(parts)):
            spellings['.'.join(parts[start:])].add(path)
    return names, spellings


def test_removed_serving_flags_are_absent_from_the_package():
    removed = (
        b'TESSERA_GLM53_SKIP_EMPTY_ROPE_CAT',
        b'TESSERA_GLM53_KDA_CONV_SPLIT',
        b'TESSERA_GLM53_FOLD_SHARED_ADD',
        b'TESSERA_MHC_FUSED_CTAS',
        b'TESSERA_RESEARCH_GLM53_NOPE',
    )
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', 'src/tessera'], cwd=ROOT).decode().split('\0')[:-1]
    matches = {}
    for relative in paths:
        path = ROOT / relative
        if path.suffix in ('.py', '.json', '.rs', '.cpp', '.h'):
            source = path.read_bytes()
            if relative == 'src/tessera/serving/runtime_contract.json':
                contract = json.loads(source)
                del contract['changelog']
                source = json.dumps(contract).encode()
            hits = [flag.decode() for flag in removed if flag in source]
            if hits:
                matches[relative] = hits
    assert not matches


def _ratcheted_directory_reads(root, listed):
    # Pinned vendored third-party code, not repo code. Both this exact path
    # and the byte-for-byte scanner pin are required; no other exemption.
    relative = 'tools/ci/check_no_secret_leak.py'
    try:
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    except OSError:
        return listed
    if digest != 'decd9ce671299ece1b245811af459349ed9932ee9b81b2c4c7a13cf96b94f609':
        return listed
    return {path: lines for path, lines in listed.items() if path != relative}


def _exceeds_unnamed_directory_read_ceiling(modules: int, sites: int) -> bool:
    return modules > _UNNAMED_DIRECTORY_READ_MODULES or sites > _UNNAMED_DIRECTORY_READ_SITES


@pytest.mark.parametrize("modules, sites, exceeds", [
    (_UNNAMED_DIRECTORY_READ_MODULES, _UNNAMED_DIRECTORY_READ_SITES, False),
    (_UNNAMED_DIRECTORY_READ_MODULES - 1, _UNNAMED_DIRECTORY_READ_SITES, False),
    (_UNNAMED_DIRECTORY_READ_MODULES, _UNNAMED_DIRECTORY_READ_SITES - 1, False),
    (_UNNAMED_DIRECTORY_READ_MODULES + 1, _UNNAMED_DIRECTORY_READ_SITES, True),
    (_UNNAMED_DIRECTORY_READ_MODULES, _UNNAMED_DIRECTORY_READ_SITES + 1, True),
    # Fewer modules with more sites is still a gained read; a tuple comparison
    # orders on the module count first and lets it through.
    (_UNNAMED_DIRECTORY_READ_MODULES - 1, _UNNAMED_DIRECTORY_READ_SITES + 1, True),
    (1, _UNNAMED_DIRECTORY_READ_SITES + 1, True),
    (_UNNAMED_DIRECTORY_READ_MODULES + 1, 1, True),
])
def test_the_unnamed_directory_read_ceiling_bounds_modules_and_sites_independently(
        modules, sites, exceeds):
    assert _exceeds_unnamed_directory_read_ceiling(modules, sites) is exceeds


def test_this_repository_does_not_gain_an_unnamed_directory_read():
    checkout = subprocess.check_output(
        ['git', 'rev-parse', '--show-toplevel'], cwd=ROOT, text=True).strip()
    assert Path(checkout).resolve() == ROOT.resolve(), 'census must use the repository checkout'
    listed = _ratcheted_directory_reads(ROOT, _unnamed_directory_reads(ROOT))
    sites = sum(len(lines) for lines in listed.values())
    print(f'directory census: modules={len(listed)} sites={sites}')
    assert not _exceeds_unnamed_directory_read_ceiling(len(listed), sites), (
        "a directory read whose base cannot be named was added; name its base, "
        "or raise the ceiling here with the reason", len(listed), sites, sorted(listed))


def test_only_the_hash_pinned_vendored_scanner_is_exempt(tmp_path):
    relative = 'tools/ci/check_no_secret_leak.py'
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / relative).read_bytes())
    listed = {relative: [152], 'tools/own_reader.py': [7]}
    assert _ratcheted_directory_reads(tmp_path, listed) == {'tools/own_reader.py': [7]}


def test_a_one_byte_vendor_change_counts_again(tmp_path):
    relative = 'tools/ci/check_no_secret_leak.py'
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / relative).read_bytes() + b'\n')
    listed = {relative: [152]}
    assert _ratcheted_directory_reads(tmp_path, listed) == listed


def test_the_same_vendor_bytes_at_an_unpinned_path_count_again(tmp_path):
    relative = 'other/check_no_secret_leak.py'
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / 'tools/ci/check_no_secret_leak.py').read_bytes())
    listed = {relative: [152]}
    assert _ratcheted_directory_reads(tmp_path, listed) == listed


_needs_rust = pytest.mark.skipif(
    not os.environ.get(RUST_SCANNER), reason=f'{RUST_SCANNER} names no tessera-srcdeps-rs binary')


def _canonical(scanned):
    """One byte string per scan result, with repository-relative paths, so any checkout of a commit hashes alike."""
    def relative(path):
        return path.relative_to(ROOT).as_posix()
    return json.dumps({relative(path): {'found': sorted(map(relative, scan.found)), 'unknown': scan.unknown,
                                        'unplaced': scan.unplaced, 'unnamed': scan.unnamed,
                                        'executes': scan.executes} for path, scan in scanned.items()},
                      sort_keys=True, separators=(',', ':')).encode()


@_needs_rust
def test_the_rust_scan_answers_this_repository_as_the_python_reference_does():
    modules, spellings = _repository_modules(ROOT)
    reply = _rust_scan(_rust_binary(), 'scan', ROOT, modules, spellings)
    assert 'declined' not in reply, reply.get('declined')
    rust, python = _canonical(_from_reply(reply, modules)), _canonical(
        _python_scan(ROOT, modules, spellings, lambda path: ast.parse(path.read_text())))
    print(f'parity: files={len(modules)} rust_sha256={hashlib.sha256(rust).hexdigest()} '
          f'python_sha256={hashlib.sha256(python).hexdigest()}')
    assert rust == python


@_needs_rust
def test_the_rust_scan_visits_this_repository_in_the_python_order():
    modules, spellings = _repository_modules(ROOT)
    reply = _rust_scan(_rust_binary(), 'facts', ROOT, modules, spellings)
    assert 'declined' not in reply, reply.get('declined')
    python = [_scan_facts(path, _Scanner.scan(ast.parse(path.read_text()), path, module))
              for path, module in modules.items()]
    differ = [(r, p) for r, p in zip(reply['files'], python) if r != p]
    assert len(reply['files']) == len(python) and not differ, differ[:1]


def test_the_repository_census_uses_the_full_checkout_runner():
    entry = f'"//tests:{Path(__file__).stem}": struct(tags = ["runner"]'
    assert entry in (ROOT / 'tools/bazel/nonhermetic.bzl').read_text(), (
        'a repository-wide census must run against the complete Git checkout, not partial runfiles')
