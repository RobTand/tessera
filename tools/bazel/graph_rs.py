"""Run the dependency evidence, graph and BUILD generator in Rust, when selected.

rust/crates/tessera-graph-rs ports evidence.py, graph.py, build_files.generate
and graph_impact_tessera.measure_tree. The Python code stays the default and
the differential oracle. Set both variables to select Rust:

    TESSERA_GRAPH_RS         absolute, normalized path of the release binary
    TESSERA_GRAPH_RS_SHA256  the SHA-256 of its bytes, 64 lowercase hex digits

The configuration is checked before anything else, by the loader the
tessera-srcdeps-rs bridge uses (source_dependencies.pinned_binary): no link in
any component, a regular executable file, bytes that hash to the pin. Those
bytes run from a sealed memfd. A nonzero exit, a reply that is not strict JSON
and an answer outside the schema raise GraphRsError; there is no silent fall
back to Python.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from tessera._dev import source_dependencies as sd  # noqa: E402

BINARY = 'TESSERA_GRAPH_RS'
PIN = 'TESSERA_GRAPH_RS_SHA256'
SCHEMA = 'tessera-graph-rs.v1'
GraphRsError = sd.PinnedBinaryError


def _integer(value):
    return type(value) is int


def _texts(value):
    return type(value) is list and all(type(item) is str for item in value)


def _mapping(check):
    return lambda value: type(value) is dict and all(check(item) for item in value.values())


# Checks for the independent figures. The core checks data_only_reach against reach.
FIGURES = {
    'reach': _mapping(_texts), 'test_packages': _mapping(lambda value: type(value) is str),
    'base_package_max_reach': lambda value: value is None, 'edge_diff': lambda value: value is None,
    'test_count': _integer, 'source_files': _integer,
    'edges': lambda value: type(value) is list and all(_texts(edge) and len(edge) == 2 for edge in value),
    'loc': _mapping(_integer), 'dependents': _mapping(_integer),
    'u_pct': lambda value: type(value) is float, 'loc_u_pct': lambda value: type(value) is float,
    'scc_max': _integer, 'scc_members': _texts,
    'components': lambda value: type(value) is list and all(_texts(component) for component in value),
    'reach_median': lambda value: type(value) is int or type(value) is float, 'reach_p90': _integer,
    'reach_max': _integer,
    'edge_groups': lambda value: (type(value) is dict and set(value) == {'test_to_test', 'conftest_source'}
                                  and all(_texts(group) for group in value.values())),
    'selectors': _mapping(_texts),
}


def configured(environ=None):
    """The verified bytes of the selected binary, or None when Rust is not selected; a bad configuration raises."""
    return sd.pinned_binary(BINARY, PIN, environ)


def run(selected, command, root, files):
    """The checked envelope of `tessera-graph-rs COMMAND --root ROOT` over `files`, run from the verified bytes."""
    completed = sd.run_pinned(selected, BINARY, (command, '--root', os.fspath(root)),
                              b'\0'.join(os.fsencode(file) for file in files))
    if completed.returncode != 0:
        raise GraphRsError(f'{BINARY}: tessera-graph-rs {os.fsdecode(command)} exited {completed.returncode}: '
                           + completed.stderr.decode(errors='replace')[-2000:])
    response = sd.strict_json(completed.stdout, BINARY)
    if (type(response) is not dict or response.get('schema') != SCHEMA or response.get('command') != command
            or set(response) not in ({'schema', 'command', 'result'}, {'schema', 'command', 'refusal'})):
        raise GraphRsError(f'{BINARY}: tessera-graph-rs {command} answered outside schema {SCHEMA}')
    return response


def generate(selected, root, files, keys, refusal):
    """build_files.generate in Rust: {key: text} for exactly `keys`; a refusal raises `refusal`."""
    response = run(selected, 'generate', root, files)
    if 'refusal' in response:
        if type(response['refusal']) is not str:
            raise GraphRsError(f'{BINARY}: tessera-graph-rs generate refused without a message')
        raise refusal(response['refusal'])
    outputs = response['result']
    if type(outputs) is not dict or set(outputs) != set(keys) or not all(type(text) is str for text in outputs.values()):
        raise GraphRsError(f'{BINARY}: tessera-graph-rs generate answered other BUILD keys than '
                           + ', '.join(sorted(keys)))
    return outputs


def measure(selected, root, files, validate_data_only_reach):
    """graph_impact_tessera.measure_tree in Rust."""
    figures = run(selected, 'measure', root, files).get('result')
    if type(figures) is not dict or figures.keys() - {'data_only_reach'} != FIGURES.keys() or not all(
            check(figures[key]) for key, check in FIGURES.items()):
        raise GraphRsError(f'{BINARY}: tessera-graph-rs measure answered other figures than '
                           'graph_impact_tessera measures')
    try:
        validate_data_only_reach(figures)
    except ValueError as error:
        raise GraphRsError(f'{BINARY}: {error}') from error
    return figures
