#!/usr/bin/env python3
"""Plan CPU shards for impacted PR selections and full runs.

The disjoint union includes every eligible rule from `bazel query //...`,
including non-test build targets. Each separate Run request retains the PR
gate's 45-minute limit, without putting long label lists in Run actions.
"""
import argparse
import base64
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_partition  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = Path('tools/bazel/full_targets')
ARCHES = ('amd64', 'arm64')
# Rob, 2026-11-06: six shards target the slowest one inside Mergify's 30-minute
# checks_timeout. Land only at <= 25 min per shard; never raise the timeout.
COUNT = 6


def populations(query_xml):
    records = {}
    for rule in ET.fromstring(query_xml):
        if rule.tag != 'rule':
            continue
        label = rule.attrib['name'].removeprefix('@@').removeprefix('@')
        if not label.startswith('//') or label in records or any(c.isspace() for c in label):
            raise ValueError('query contains unsupported or duplicate labels')
        records[label] = {
            'test': rule.attrib['class'].endswith('_test'),
            'tags': {tag.attrib['value'] for tag in rule.findall("list[@name='tags']/string")},
        }
    if not records:
        raise ValueError('full query contains no rules')
    return {arch: {
        'rules': sorted(label for label, info in records.items()
                        if not info['tags'] & ({'manual', 'gpu', 'runner'} if arch == 'arm64'
                                               else {'manual', 'gpu'})),
        'tests': sorted(label for label, info in records.items() if info['test']
                        and not info['tags'] & ({'manual', 'gpu', 'runner'} if arch == 'arm64'
                                               else {'manual', 'gpu'})),
    } for arch in ARCHES}


def partition(population, durations, count=COUNT, *, max_files=None):
    unknown = gate_partition.default_unknown_seconds(durations)
    parts = [{'rules': list(row['files']), 'tests': row['files'],
              'estimated_seconds': row['estimated_seconds']}
             for row in gate_partition.shards(population['tests'], durations, count,
                                               unknown_seconds=unknown, max_files=max_files)]
    for label in sorted(set(population['rules']) - set(population['tests'])):
        min(parts, key=lambda part: len(part['rules']))['rules'].append(label)
    for part in parts:
        part['rules'].sort()
    return parts


def target_durations(root):
    return json.loads((root / 'tools/ci/full_target_durations.json').read_text())['seconds']


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def selected_digest(base, head, shards):
    """Bind each ordered assignment to the two revisions. A sibling can supply its hash."""
    return _digest([base, head, [_digest(part) if isinstance(part, dict) else part for part in shards]])


def selected_plan(base, head, tests, selected, build, durations):
    """One full shard supplies both budgets. A single test cannot be split across Runs."""
    if len(selected) < 2:
        return None
    cap = math.ceil(len(tests) / COUNT)
    unknown = gate_partition.default_unknown_seconds(durations)
    costs = {label: durations.get(label, unknown) for label in tests}
    # Keep a decimal timing on the budget boundary in the smaller shard count.
    seconds = {label: Fraction(str(cost)) for label, cost in costs.items()}
    total = sum(seconds.values())
    by_time = math.ceil(COUNT * sum(seconds[label] for label in selected) / total) if total else 0
    count = min(COUNT, len(selected), max(math.ceil(len(selected) / cap), by_time))
    if count <= 1:
        return None
    parts = partition({'tests': selected, 'rules': [*selected, *build]}, costs, count, max_files=cap)
    shards = [{'selected': part['tests'], 'build': sorted(set(part['rules']) - set(part['tests']))}
              for part in parts]
    return {'shards': shards, 'digest': selected_digest(base, head, shards)}


def selected_arguments(plan, index):
    """Send only this assignment and the hashes of its siblings."""
    shards = plan['shards']
    witness = [part if i == index else _digest(part) for i, part in enumerate(shards)]
    payload = base64.b64encode(zlib.compress(json.dumps(witness).encode())).decode()
    return [str(index), plan['digest'], payload]


def selected_assignment(base, head, index, digest, payload):
    try:
        index = int(index)
        witness = json.loads(zlib.decompress(base64.b64decode(payload, validate=True)))
        if (not isinstance(witness, list) or not 2 <= len(witness) <= COUNT
                or index not in range(len(witness)) or not isinstance(witness[index], dict)
                or set(witness[index]) != {'selected', 'build'}
                or any(not isinstance(part, str) for i, part in enumerate(witness) if i != index)
                or selected_digest(base, head, witness) != digest):
            raise ValueError
        return witness[index], {'index': index, 'count': len(witness), 'digest': digest}
    except (ValueError, zlib.error) as error:
        raise ValueError('invalid selected shard coordinates, assignment or plan digest') from error


def planned(root, query_xml):
    durations = target_durations(root)
    files, manifest = {}, {'schema': 'tessera.full-shards.v1', 'architectures': {}}
    for arch, population in populations(query_xml).items():
        shards = []
        for index, part in enumerate(partition(population, durations)):
            path = DIRECTORY / f'{arch}-{index}.targets'
            data = ''.join(label + '\n' for label in part['rules'])
            files[path] = data
            shards.append({**part, 'index': index, 'file': path.as_posix(),
                           'sha256': hashlib.sha256(data.encode()).hexdigest()})
        manifest['architectures'][arch] = shards
    return files, manifest


def generate(root, query_xml):
    files, manifest = planned(root, query_xml)
    (root / DIRECTORY).mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        (root / path).write_text(data)
    (root / DIRECTORY / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def validate(root, query_xml, arch, index):
    if arch not in ARCHES or type(index) is not int or index not in range(COUNT):
        raise ValueError('invalid full-shard coordinates')
    files, expected = planned(root, query_xml)
    try:
        actual = json.loads((root / DIRECTORY / 'manifest.json').read_text())
        if actual != expected or any((root / path).read_text() != data for path, data in files.items()):
            raise ValueError('full target lists differ from live query; regenerate full_shards.py')
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError('full target lists are absent or malformed; regenerate full_shards.py') from error
    part = expected['architectures'][arch][index]
    return {**part, 'path': str(root / part['file'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--query-xml', type=Path)
    args = parser.parse_args()
    xml = args.query_xml.read_text() if args.query_xml else subprocess.check_output(
        ['bazel', '--max_idle_secs=300', 'query', '--lockfile_mode=error', '--output=xml', '//...'],
        cwd=ROOT, text=True)
    if args.check:
        validate(ROOT, xml, 'amd64', 0)
    else:
        generate(ROOT, xml)


if __name__ == '__main__':
    main()
