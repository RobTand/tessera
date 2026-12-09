"""The Tessera code a cell's ``serving_source_sha256`` names.

The digest is only useful if it cannot be SHORT: a source file it skipped is
code that can change under a cell without moving the digest. These tests hold
it to every source file in the package, check it is a function of those files'
paths and bytes and nothing else, and check the contract's grammar for it.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import shutil
from pathlib import Path
import sys

import pytest

from tessera.serving import source_identity
from tessera.serving.contract import cell_runtime_code, load_serving_contract, validate_serving_contract
from tessera.serving.source_identity import (
    SOURCE_IDENTITY_ALGORITHM,
    serving_source_files,
    serving_source_sha256,
)

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SRC / "tessera"


def _copy(tmp_path, name="src"):
    root = tmp_path / name
    shutil.copytree(PACKAGE, root / "tessera", ignore=shutil.ignore_patterns("__pycache__"))
    return root


def test_the_digest_is_a_sha256_named_by_its_algorithm():
    digest = serving_source_sha256(SRC)
    assert len(digest) == 64 and int(digest, 16) >= 0
    assert serving_source_sha256(SRC) == digest
    assert SOURCE_IDENTITY_ALGORITHM == "tessera.package_source.v1"


def test_every_python_and_native_source_is_covered_and_nothing_else():
    covered = {path.relative_to(SRC).as_posix() for path in serving_source_files(SRC)}
    python = {path.relative_to(SRC).as_posix() for path in PACKAGE.rglob("*.py")
              if "__pycache__" not in path.parts}
    assert python <= covered
    assert "tessera/serving/csrc/window_gemv.cu" in covered
    assert "tessera/serving/runtime_contract.json" not in covered
    assert all(Path(name).suffix in {".py", ".cu", ".cuh", ".cpp", ".c", ".cc", ".h", ".hpp"}
               for name in covered)


def test_the_default_root_is_the_package_this_module_came_from():
    assert serving_source_sha256() == serving_source_sha256(SRC)


def test_the_digest_depends_on_the_files_not_where_they_sit(tmp_path):
    assert serving_source_sha256(_copy(tmp_path)) == serving_source_sha256(SRC)


def test_bytecode_and_data_files_do_not_move_the_digest(tmp_path):
    root = _copy(tmp_path)
    base = serving_source_sha256(root)
    cache = root / "tessera" / "serving" / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "scheme.cpython-314.pyc").write_bytes(b"\x00bytecode")
    contract = root / "tessera" / "serving" / "runtime_contract.json"
    contract.write_text(contract.read_text() + "\n")
    fresh = tmp_path / "fresh"
    shutil.copytree(root, fresh)
    assert serving_source_sha256(fresh) == base


@pytest.mark.parametrize("relative", [
    "tessera/serving/fp8_route.py",          # a serving route
    "tessera/kernel_a4.py",                  # reached by a function-local import
    "tessera/serving/csrc/window_gemv.cu",   # a native source
])
def test_a_source_edit_moves_the_digest(tmp_path, relative):
    root = _copy(tmp_path)
    base = serving_source_sha256(root)
    path = root / relative
    path.write_bytes(path.read_bytes() + b"\n// edit\n" if path.suffix == ".cu"
                     else path.read_bytes() + b"\n# edit\n")
    edited = tmp_path / "edited"
    shutil.copytree(root, edited)
    assert serving_source_sha256(edited) != base


def test_a_tree_without_the_serving_plugin_is_refused(tmp_path):
    (tmp_path / "tessera").mkdir()
    with pytest.raises(FileNotFoundError, match="serving plugin"):
        serving_source_sha256(tmp_path)


def _cell_with(**runtime):
    contract = json.loads(json.dumps(load_serving_contract()))
    contract["lane_eligibility"]["cells"][0]["runtime"].update(runtime)
    return contract


def test_the_contract_accepts_a_cell_that_names_its_code():
    contract = _cell_with(tessera_commit="a" * 40, serving_source_sha256="b" * 64)
    validate_serving_contract(contract)
    cell = contract["lane_eligibility"]["cells"][0]
    assert cell_runtime_code(cell) == ("a" * 40, "b" * 64)
    assert cell_runtime_code({"runtime": {}}) is None


@pytest.mark.parametrize("runtime, match", [
    ({"tessera_commit": "a" * 40}, "both fields or neither"),
    ({"serving_source_sha256": "b" * 64}, "both fields or neither"),
    ({"tessera_commit": "A" * 40, "serving_source_sha256": "b" * 64}, "40-hex"),
    ({"tessera_commit": "a" * 40, "serving_source_sha256": "b" * 63}, "64 lowercase hex"),
    ({"tessera_commit": "a" * 40, "serving_source_sha256": None}, "64 lowercase hex"),
])
def test_the_contract_refuses_a_half_or_malformed_code_scope(runtime, match):
    with pytest.raises(ValueError, match=match):
        validate_serving_contract(_cell_with(**runtime))


# Additive package source identities; no wire or qualified record migration.

V1 = 'tessera.package_source.v1'
ENCODER_V1 = 'tessera.encoder_source.v1'
V2 = 'tessera.package_source.v2'
CPP = (b'constexpr char embedded[] = R"BIN(before\0after)BIN";\n'
       b'static_assert(sizeof(embedded) == 13);\n'
       b'static_assert(embedded[6] == 0);\n'
       b'static_assert(embedded[7] == \'a\');\n'
       b'int main() { return embedded[12]; }\n')



def _cached_unit():
    # tessera.cached_unit imports torch; the serving cases still run without it.
    return pytest.importorskip("tessera.cached_unit")


def literal(records, *, profile=None, framed=False):
    h = hashlib.sha256(b'' if profile is None else profile.encode('ascii') + b'\0')
    for name, raw in sorted(records.items(), key=lambda entry: entry[0].encode('utf-8')):
        name = name.encode('utf-8')
        h.update(len(name).to_bytes(8, 'big') + name if framed else name + b'\0')
        h.update(len(raw).to_bytes(8, 'big') + raw if framed else raw + b'\0')
    return h.hexdigest()


def package(root, records):
    directory = root / 'tessera'
    (directory / 'serving').mkdir(parents=True)
    for name, raw in records.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return directory


@pytest.mark.parametrize('owner', ['encoder', 'serving'])
def test_counterexample_separates_v2_without_changing_v1(tmp_path, owner):
    embedded_name = b'tessera/b.py' if owner == 'serving' else b'b.py'
    merged = {'__init__.py': b'', 'a.py': b'first\0' + embedded_name + b'\0second'}
    split = {'__init__.py': b'', 'a.py': b'first', 'b.py': b'second'}
    maps = []
    for name, files in [('merged', merged), ('split', split)]:
        root = tmp_path / name
        directory = package(root, files)
        if owner == 'encoder':
            observed = _cached_unit()._encoder_source_profiles(directory)
            expected_v1 = literal(files)
        else:
            observed = source_identity.serving_source_profiles(root)
            prefixed = {'tessera/' + key: value for key, value in files.items()}
            expected_v1 = literal(prefixed, profile=V1)
        maps.append(observed)
        assert observed[ENCODER_V1 if owner == 'encoder' else V1] == expected_v1
    legacy_name = ENCODER_V1 if owner == 'encoder' else V1
    assert maps[0][legacy_name] == maps[1][legacy_name]
    assert maps[0][V2] != maps[1][V2]


@pytest.mark.parametrize('owner', ['encoder', 'serving'])
def test_legitimate_cpp_nul_and_exact_v2_frame(tmp_path, owner):
    records = {'__init__.py': b'', 'embedded.cpp': CPP, 'é.py': b'utf8 name'}
    directory = package(tmp_path, records)
    if owner == 'encoder':
        actual = _cached_unit()._encoder_source_profiles(directory)
        legacy_name, legacy_tag = ENCODER_V1, None
    else:
        actual = source_identity.serving_source_profiles(tmp_path)
        records = {'tessera/' + key: value for key, value in records.items()}
        legacy_name, legacy_tag = V1, V1
    assert actual == {legacy_name: literal(records, profile=legacy_tag),
                      V2: literal(records, profile=V2, framed=True)}
    assert CPP.count(b'\0') == 1 and len(CPP) == 196


def test_serving_snapshot_cache_and_result_isolation(tmp_path):
    root = package(tmp_path, {'__init__.py': b'original'})
    first = source_identity.serving_source_profiles(tmp_path)
    assert source_identity.serving_source_sha256(tmp_path) == first[V1]
    first[V2] = '0' * 64
    observed = source_identity.serving_source_profiles(tmp_path)
    assert observed[V2] != '0' * 64
    (root / '__init__.py').write_bytes(b'changed')
    assert source_identity.serving_source_profiles(tmp_path) == observed


def test_cached_encoder_profiles_preserve_the_legacy_api():
    _cached_unit().encoder_source_sha256.cache_clear()
    expected = _cached_unit().encoder_source_sha256()
    profiles = _cached_unit().encoder_source_profiles()
    assert profiles[ENCODER_V1] == expected
    assert len(profiles[V2]) == 64
    profiles[V2] = '0' * 64
    assert _cached_unit().encoder_source_profiles()[V2] != '0' * 64


def test_missing_install_is_a_named_precondition(monkeypatch):
    def absent_distribution(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, 'distribution', absent_distribution)
    with pytest.raises(pytest.skip.Exception,
                       match='requires a noneditable Git package'):
        test_actual_installed_git_package_keeps_legacy_bytes()


def test_actual_installed_git_package_keeps_legacy_bytes():
    try:
        dist = metadata.distribution('tessera-quant')
    except metadata.PackageNotFoundError:
        pytest.skip('the installed-source control requires a noneditable Git package')
    direct_url = dist.read_text('direct_url.json')
    if direct_url is None:
        pytest.skip('the installed-source control requires a Git-provenanced package')
    url = json.loads(direct_url)
    if 'vcs_info' not in url or url.get('dir_info', {}).get('editable', False):
        pytest.skip('the installed-source control requires a noneditable Git package')
    commit = url['vcs_info']['commit_id']
    assert len(commit) == 40 and all(c in '0123456789abcdef' for c in commit)
    root = Path(str(dist.locate_file('tessera'))).resolve()
    assert root.is_relative_to(Path(sys.prefix).resolve())
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*'))
             if p.is_file() and p.suffix in {'.py', '.cu', '.cuh', '.cpp', '.h'}}
    result = _cached_unit()._encoder_source_profiles(root)
    legacy_digest = hashlib.sha256()
    for name in sorted(files, key=Path):
        legacy_digest.update(name.encode() + b'\0' + files[name] + b'\0')
    assert result[ENCODER_V1] == legacy_digest.hexdigest()
    assert result[V2] == literal(files, profile=V2, framed=True)
    print(json.dumps({'actual_package': str(root), 'commit': commit,
                      'files': len(files), 'legacy_sha256': result[ENCODER_V1]},
                     sort_keys=True))
