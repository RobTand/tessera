"""Plan full CPU shards and impacted PR shards from the eligible Bazel targets."""
import base64
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_partition  # noqa: E402

ARCHES = ('amd64', 'arm64')
# Rob chose six shards on 2026-11-06 to fit the 30-minute queue timeout.
COUNT = 6


def populations(query_xml):
    records = {}
    try:
        query = ET.fromstring(query_xml)
        if query.tag != 'query':
            raise ValueError('expected a Bazel query')
        for rule in query.findall('rule'):
            label = rule.attrib['name'].removeprefix('@@').removeprefix('@')
            if not label.startswith('//') or label in records or any(c.isspace() for c in label):
                raise ValueError('query contains unsupported or duplicate labels')
            tags = {tag.attrib['value'] for tag in rule.findall("list[@name='tags']/string")}
            records[label] = rule.attrib['class'].endswith('_test'), tags
    except (ET.ParseError, KeyError) as error:
        raise ValueError('malformed Bazel query XML') from error
    if not records:
        raise ValueError('full query contains no rules')
    populations = {}
    for arch in ARCHES:
        excluded = {'manual', 'gpu', 'runner'} if arch == 'arm64' else {'manual', 'gpu'}
        rules = sorted(label for label, (_, tags) in records.items() if not excluded.intersection(tags))
        populations[arch] = {'rules': rules, 'tests': [label for label in rules if records[label][0]]}
    return populations


def partition(population, durations, count=COUNT, *, max_files=None):
    unknown = gate_partition.default_unknown_seconds(durations)
    parts = [{'index': row['index'], 'rules': list(row['files']), 'tests': row['files'],
              'estimated_seconds': row['estimated_seconds']}
             for row in gate_partition.shards(population['tests'], durations, count,
                                              unknown_seconds=unknown, max_files=max_files)]
    for label in sorted(set(population['rules']) - set(population['tests'])):
        min(parts, key=lambda part: len(part['rules']))['rules'].append(label)
    for part in parts:
        part['rules'].sort()
    return parts


def _pattern_bytes(rules):
    return ''.join(label + '\n' for label in rules).encode()


def target_durations(root):
    try:
        durations = json.loads((root / 'tools/ci/full_target_durations.json').read_text())['seconds']
        if not isinstance(durations, dict):
            raise ValueError('expected a seconds map')
        return durations
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError('invalid or missing full_target_durations.json') from error


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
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
    architectures = {arch: partition(population, durations) for arch, population in populations(query_xml).items()}
    for parts in architectures.values():
        for part in parts:
            part['sha256'] = hashlib.sha256(_pattern_bytes(part['rules'])).hexdigest()
    return {'schema': 'tessera.full-shards.v2', 'architectures': architectures,
            'plan_digest': _digest(architectures)}


def require_coordinates(arch, index):
    if arch not in ARCHES or type(index) is not int or index not in range(COUNT):
        raise ValueError('invalid full-shard coordinates')


def select_shard(root, query_xml, arch, index, target_dir):
    require_coordinates(arch, index)
    plan = planned(root, query_xml)
    part = plan['architectures'][arch][index]
    path = Path(target_dir) / f'full-{arch}-{index}.targets'
    path.write_bytes(_pattern_bytes(part['rules']))
    return {**part, 'plan_digest': plan['plan_digest'], 'path': str(path)}
