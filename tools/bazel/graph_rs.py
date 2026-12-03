"""Run the dependency evidence, graph and BUILD generator in Rust, when selected.

rust/crates/tessera-graph-rs ports evidence.py, graph.py, build_files.generate
and graph_impact_tessera.measure_tree. The Python code stays the default and
the differential oracle. Set both variables to select Rust:

    TESSERA_GRAPH_RS         absolute path of the release binary
    TESSERA_GRAPH_RS_SHA256  the SHA-256 of its bytes, 64 lowercase hex digits

The configuration is checked before anything else. A path without its pin, a
pin without its path, a relative path, a symbolic link, a file that is not
regular, a digest mismatch, a nonzero exit or a malformed answer raises
GraphRsError: there is no silent fall back to Python. The pinned bytes are read
once and run from a private copy, so the file at the path can not change
between the check and the run.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

BINARY = 'TESSERA_GRAPH_RS'
PIN = 'TESSERA_GRAPH_RS_SHA256'
SCHEMA = 'tessera-graph-rs.v1'
DIGEST = re.compile(r'[0-9a-f]{64}')
# measure_tree's figures: each key and the JSON type of its value.
FIGURES = {'reach': dict, 'test_packages': dict, 'base_package_max_reach': type(None), 'edge_diff': type(None),
           'test_count': int, 'source_files': int, 'edges': list, 'loc': dict, 'dependents': dict,
           'u_pct': float, 'loc_u_pct': float, 'scc_max': int, 'scc_members': list, 'components': list,
           'reach_median': (int, float), 'reach_p90': int, 'reach_max': int, 'edge_groups': dict, 'selectors': dict}
EDGE_GROUPS = {'test_to_test', 'conftest_source'}


class GraphRsError(RuntimeError):
    """The Rust engine was selected and cannot give a trusted answer."""


def configured(environ=None):
    """(binary, pin) when Rust is selected, None when it is not; a bad configuration raises."""
    environ = os.environ if environ is None else environ
    if BINARY not in environ:
        if PIN in environ:
            raise GraphRsError(f'{PIN} is set but {BINARY} is not')
        return None
    path, pin = environ[BINARY], environ.get(PIN)
    if not os.path.isabs(path):
        raise GraphRsError(f'{BINARY} must be an absolute path, not {path!r}')
    if pin is None or not DIGEST.fullmatch(pin):
        raise GraphRsError(f'{PIN} must be the 64-digit lowercase SHA-256 of {path}')
    return Path(path), pin


def pinned_bytes(path, pin):
    """The binary's bytes, read through one descriptor that refuses links and FIFOs."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as error:
        raise GraphRsError(f'{BINARY}: cannot open {path} without following links: {error}') from None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise GraphRsError(f'{BINARY}: {path} is not a regular file')
        with os.fdopen(descriptor, 'rb', closefd=False) as binary:
            data = binary.read()
    finally:
        os.close(descriptor)
    digest = hashlib.sha256(data).hexdigest()
    if digest != pin:
        raise GraphRsError(f'{BINARY}: {path} has SHA-256 {digest}, {PIN} pins {pin}')
    return data


def _answer(command, completed):
    if completed.returncode != 0:
        raise GraphRsError(f'tessera-graph-rs {command} exited {completed.returncode}: '
                           + completed.stderr.decode(errors='replace')[-2000:])
    try:
        response = json.loads(completed.stdout)
    except ValueError as error:
        raise GraphRsError(f'tessera-graph-rs {command} wrote no JSON object: {error}') from None
    if (not isinstance(response, dict) or response.get('schema') != SCHEMA or response.get('command') != command
            or set(response) not in ({'schema', 'command', 'result'}, {'schema', 'command', 'refusal'})):
        raise GraphRsError(f'tessera-graph-rs {command} answered outside schema {SCHEMA}')
    return response


def run(selected, command, root, files):
    """The JSON answer of `tessera-graph-rs COMMAND --root ROOT` over `files`."""
    data = pinned_bytes(*selected)
    try:
        with tempfile.TemporaryDirectory(prefix='tessera-graph-rs-') as private:
            executable = os.path.join(private, 'tessera-graph-rs')
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            with os.fdopen(os.open(executable, flags, 0o500), 'wb') as copy:
                copy.write(data)
            completed = subprocess.run([executable, command, '--root', os.fspath(root)], capture_output=True,
                                       input=b'\0'.join(os.fsencode(file) for file in files), check=False)
    except OSError as error:
        raise GraphRsError(f'tessera-graph-rs {command} could not run: {error}') from None
    return _answer(command, completed)


def generate(selected, root, files, keys, refusal):
    """build_files.generate in Rust: {key: text} for exactly `keys`; a refusal raises `refusal`."""
    response = run(selected, 'generate', root, files)
    if 'refusal' in response:
        if not isinstance(response['refusal'], str):
            raise GraphRsError('tessera-graph-rs generate refused without a message')
        raise refusal(response['refusal'])
    outputs = response['result']
    if (not isinstance(outputs, dict) or set(outputs) != set(keys)
            or not all(isinstance(text, str) for text in outputs.values())):
        raise GraphRsError('tessera-graph-rs generate answered other BUILD keys than ' + ', '.join(sorted(keys)))
    return outputs


def measure(selected, root, files):
    """graph_impact_tessera.measure_tree in Rust."""
    response = run(selected, 'measure', root, files)
    figures = response.get('result')
    if (not isinstance(figures, dict) or set(figures) != set(FIGURES)
            or any(isinstance(figures[key], bool) or not isinstance(figures[key], kind) for key, kind in FIGURES.items())
            or set(figures['edge_groups']) != EDGE_GROUPS):
        raise GraphRsError('tessera-graph-rs measure answered other figures than graph_impact_tessera measures')
    return figures
