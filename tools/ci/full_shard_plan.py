"""Plan six duration-balanced CPU shards per architecture from a Bazel query."""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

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


def partition(population, durations):
    unknown = gate_partition.default_unknown_seconds(durations)
    parts = [{'index': row['index'], 'rules': list(row['files']), 'tests': row['files'],
              'estimated_seconds': row['estimated_seconds']}
             for row in gate_partition.shards(population['tests'], durations, COUNT, unknown_seconds=unknown)]
    for label in sorted(set(population['rules']) - set(population['tests'])):
        min(parts, key=lambda part: len(part['rules']))['rules'].append(label)
    for part in parts:
        part['rules'].sort()
    return parts


def _pattern_bytes(rules):
    return ''.join(label + '\n' for label in rules).encode()


def planned(root, query_xml):
    try:
        durations = json.loads((root / 'tools/ci/full_target_durations.json').read_text())['seconds']
        if not isinstance(durations, dict):
            raise ValueError('expected a seconds map')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError('invalid or missing full_target_durations.json') from error
    architectures = {arch: partition(population, durations) for arch, population in populations(query_xml).items()}
    for parts in architectures.values():
        for part in parts:
            part['sha256'] = hashlib.sha256(_pattern_bytes(part['rules'])).hexdigest()
    canonical = json.dumps(architectures, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {'schema': 'tessera.full-shards.v2', 'architectures': architectures,
            'plan_digest': hashlib.sha256(canonical).hexdigest()}


def require_coordinates(arch, index):
    if arch not in ARCHES or type(index) is not int or index not in range(COUNT):
        raise ValueError('invalid full-shard coordinates')


def select_shard(root, query_xml, arch, index, target_dir):
    require_coordinates(arch, index)
    plan = planned(root, query_xml)
    part = plan['architectures'][arch][index]
    path = Path(target_dir) / f'full-{arch}-{index}.targets'
    path.write_bytes(_pattern_bytes(part['rules']))
    if hashlib.sha256(path.read_bytes()).hexdigest() != part['sha256']:
        raise ValueError('full-shard target file differs from its planned SHA-256')
    return {**part, 'plan_digest': plan['plan_digest'], 'path': str(path)}
