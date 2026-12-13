#!/usr/bin/env python3
"""Refresh the gate's file and node times from Bazel test.xml receipts.

The manifest names, for each test.xml, the tested commit, the BuildBuddy
invocation, the Bazel test label and the [index, total] shard that wrote it:

    {"runs": [{"commit": "<40 hex>", "invocation": "<id>", "label": "//tests:test_a.bytes",
               "shard": [1, 2], "junit": "<path to test.xml>", "inventory": "<path to inventory.json>"}]}

A refreshed file's lane time is the largest summed JUnit time over its runs;
its node times are the largest per node. Each refreshed file replaces its old
entries. A run that is missing a shard, failed, timed out or crashed, holds
another file's cases or a time that is not finite nonnegative seconds is
refused: it is not a timing. So is an invocation whose runs name two commits.

"inventory" is optional. It names the test.outputs/inventory.json of the same
run, and gives the file's count of fixture components: the largest over its
invocations. Each shard counts the whole file, so one inventory of an
invocation is sufficient. An inventory of another file or lane, a count that is
not a positive integer and two counts in one invocation are refused.
"""
from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from gate_junit import test_name

DURATIONS = 'tools/ci/gate_durations.json'
QUARANTINE = 'tools/ci/gate_quarantine.json'
ESTIMATOR = ('Bazel test.xml: the largest summed JUnit time of a file over its runs, every shard included; '
             'node_seconds holds the largest time of each node; '
             'component_count holds the largest inventory.json count of fixture components')


def target(label):
    """(lane, file) of a generated test label: //tests:test_a.bytes is tests/test_a.py in the bytes lane."""
    match = re.fullmatch(r'//([\w/]+):(\w+)(\.bytes)?', label)
    if not match:
        raise ValueError('not a generated test label: ' + label)
    return 'bytes' if match[3] else 'torch', f'{match[1]}/{match[2]}.py'


def timings(junit, path):
    """(node name, seconds) for each case of a green pytest test.xml of `path`.

    The node name is None for a module-level skip. Every case is read: a
    timeout, crash or collection error, a case of another file and a time that
    is not a finite nonnegative number are refused, never skipped.
    """
    root = ET.parse(junit).getroot()
    if root.tag not in ('testsuite', 'testsuites'):
        raise ValueError(f'{junit} is not JUnit XML')
    for suite in (root, *root.iter('testsuite')):
        for field in ('failures', 'errors'):
            if suite.get(field, '0') != '0':
                raise ValueError(f'{junit} reports {field}={suite.get(field)}: a red run is not a timing')
    module = path.removesuffix('.py').replace('/', '.')
    for case in root.iter('testcase'):
        classname, name = case.get('classname', ''), case.get('name', '')
        if case.find('failure') is not None or case.find('error') is not None:
            raise ValueError(f'{junit}: {classname or name} failed: a red run is not a timing')
        if 'time' not in case.attrib:
            raise ValueError(f'{junit}: {classname}::{name} has no time')
        try:
            elapsed = float(case.attrib['time'])
        except ValueError:
            elapsed = math.nan
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f'{junit}: {classname}::{name} time {case.attrib["time"]!r} '
                             'is not finite nonnegative seconds')
        if not classname and case.find('skipped') is not None and name in (path, module):
            yield None, elapsed
            continue
        if (case.get('file', '').removeprefix('./') != path or not name
                or (classname != module and not classname.startswith(module + '.'))):
            raise ValueError(f'{junit}: {classname}::{name} is not a case of {path}')
        classes = classname[len(module):].lstrip('.').replace('.', '::')
        yield (classes + '::' if classes else '') + test_name(name), elapsed


def refresh(durations, quarantine, manifest):
    """Return durations with every file of the manifest refreshed, and the files refreshed."""
    if not manifest.get('runs'):
        raise ValueError('the manifest names no run')
    shards = defaultdict(set)
    seconds = defaultdict(float)
    shard_seconds = defaultdict(lambda: defaultdict(float))
    nodes = defaultdict(lambda: defaultdict(float))
    sources = defaultdict(list)
    commits, counts = {}, {}
    for run in manifest['runs']:
        lane, path = target(run['label'])
        if not re.fullmatch(r'[0-9a-f]{40}', run.get('commit', '')):
            raise ValueError(f'{run["label"]}: the run needs its full tested commit')
        if commits.setdefault(run['invocation'], run['commit']) != run['commit']:
            raise ValueError(f'{run["label"]}: invocation {run["invocation"]} names two tested commits')
        shard = run['shard']
        if (not isinstance(shard, list) or len(shard) != 2 or any(type(value) is not int for value in shard)
                or not 1 <= shard[0] <= shard[1]):
            raise ValueError(f'{run["label"]}: shard {shard!r} is not [index, total] with 1 <= index <= total')
        key = run['invocation'], lane, path
        if not run['invocation'] or tuple(shard) in shards[key]:
            raise ValueError(f'{run["label"]}: no invocation, or shard {shard} twice')
        shards[key].add(tuple(shard))
        for name, elapsed in timings(run['junit'], path):
            if name is None or path + '::' + name not in quarantine[lane]:
                seconds[key] += elapsed
                shard_seconds[key][tuple(shard)] += elapsed
                if name is not None:
                    nodes[key][name] += elapsed
        source = {'commit': run['commit'], 'invocation': run['invocation'], 'shard': shard,
                  'junit_sha256': hashlib.sha256(Path(run['junit']).read_bytes()).hexdigest()}
        if 'inventory' in run:
            content = Path(run['inventory']).read_bytes()
            inventory = json.loads(content)
            count = inventory.get('component_count')
            if ((inventory.get('file'), inventory.get('lane')) != (path, lane) or type(count) is not int
                    or not 0 < count < 1 << 64):
                raise ValueError(f'{run["inventory"]} gives no positive component_count of {lane} {path}')
            if counts.setdefault(key, count) != count:
                raise ValueError(f'{run["label"]}: invocation {run["invocation"]} counts {counts[key]} and {count} '
                                 'components')
            source['inventory_sha256'] = hashlib.sha256(content).hexdigest()
        sources[lane, path].append(source)
    for (invocation, lane, path), seen in shards.items():
        total = next(iter(seen))[1]
        if seen != {(index, total) for index in range(1, total + 1)}:
            raise ValueError(f'{invocation} {lane} {path}: shards {sorted(seen)} are not all of {total}')
    lanes, measured = durations['lanes'], durations.setdefault('node_seconds', {})
    refreshed = sorted({(lane, path) for _, lane, path in shards})
    for lane, path in refreshed:
        keys = sorted(key for key in shards if key[1:] == (lane, path))
        lanes[lane][path] = max(round(seconds[key], 3) for key in keys)
        durations.get('worst_shard_seconds', {}).get(lane, {}).pop(path, None)
        if any(len(shards[key]) > 1 for key in keys):
            durations.setdefault('worst_shard_seconds', {}).setdefault(lane, {})[path] = {
                'seconds': max(round(max(shard_seconds[key].values(), default=0.0), 3) for key in keys),
                'shards': max(len(shards[key]) for key in keys)}
        measured.get(lane, {}).pop(path, None)
        own = defaultdict(float)
        for key in keys:
            for name, value in nodes[key].items():
                own[name] = max(own[name], round(value, 3))
        if own:
            measured.setdefault(lane, {})[path] = dict(sorted(own.items()))
        durations.get('component_count', {}).get(lane, {}).pop(path, None)
        if counted := [counts[key] for key in keys if key in counts]:
            durations.setdefault('component_count', {}).setdefault(lane, {})[path] = max(counted)
        durations.setdefault('bazel_source', {}).setdefault(lane, {})[path] = sources[lane, path]
    durations['bazel_estimator'] = ESTIMATOR
    return durations, refreshed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    path = args.root / DURATIONS
    durations, refreshed = refresh(json.loads(path.read_text()),
                                   json.loads((args.root / QUARANTINE).read_text())['lanes'],
                                   json.loads(args.manifest.read_text()))
    path.write_text(json.dumps(durations, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'refreshed': [f'{lane} {file}' for lane, file in refreshed]}))


if __name__ == '__main__':
    main()
